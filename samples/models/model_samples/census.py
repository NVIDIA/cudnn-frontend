# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The kernel census of a decode step: which kernels a step launched, in which shape, and whether those are the planned launches.

The served-by table of a sample says who serves a block.  This module holds the same statement one level down, at the kernel
launches.  Three things meet here:

* **what a block declares** -- its census entries (:class:`Kernel`, ``Block.kernels``): per kernel a canonical id, how many launches
  one call makes, and where the expected launch shape comes from.  An entry is ``exact`` (checked one by one: name, order,
  count, and the launch shape where a source is named), ``fallback`` (a reference chain or a multiply over a copy: its
  launches are attributed by family, their number is not a fact of the row) or ``host`` (the sample's own host path, listed
  and not compared);
* **what the adapters wrote down** -- the call log (:class:`Call`): for every block call of a traced step the call site, the entry
  instance that served it and the fields of the row's form as THAT instance states them, read from the object that was
  called after the call (``Block.serving``), never copied from the row;
* **what the profiler recorded** -- one :class:`Launch` per kernel and per copy of the traced steps, read from the profiler's
  exported trace (:func:`read_trace`): the name, the grid, the block, the shared memory of a thread block.

The kernel check (:func:`check_forms`, :func:`compare`; a sample runs it with ``--check-kernels``):

0. **Form, on the objects.**  Every field a provider row names in its ``form`` equals the entry's own form for the run's row
   count, and every logged call was served by an entry instance that states those same values.  A row of an entry that states
   its launch names at least one field: with none the entry would be called on its own pick, and nothing would be compared.
   A traced pass keeps one call log per traced step, and a step without its log fails the check (:meth:`Traced.judge`):
   nothing would say what served its calls.  The objects are where a form is compared: see below.
1. Every launch of a traced step is attributed.  The exact kernels must be there in the wiring order; a launch between two of
   them must belong to a family that a fallback or host row between them declares.  An unattributed kernel fails the run and is
   named.
2. Per kernel the launches of a step equal the plan's: calls x launches per call.
3. The exact launches come in the wiring order.
4. No kernel of a fallback family sits between two exact rows that have no fallback row between them.
5. An exact launch whose entry states its launch (``Block.launch_facts``) carries one of the entry's own symbols and exactly the
   entry's grid, block and shared memory.
6. Copies are listed.  Declared are the one host read that ends a step and the copies a fallback or host row makes; a copy
   between two exact rows is not.

**The rows of a per-kernel table.**  The walk of items 1 to 4 also says, for every launch record of a traced step, which
row of a per-kernel table it belongs to (:class:`Row`, ``Comparison.attributed``): the block of an exact kernel; the
blocks a gap of the wiring has on fallback or host entries, which are one row together; or the host read that ends the
step.  A row is found by its place in the wiring, never by a kernel's name.  A record the check does not attribute has
no row, and a pass with such a record has no table.

**An entry that a step calls in several forms.**  A provider row may name the call sites of its block (``ProviderRow.sites``:
per site the further fields of the entry's form there), and the family names the site of every call of its wiring
(``model.sites()``).  Every item above then holds per call site: a site carries the form of ITS call, the facts of the entry
instance of that form, and the call log says which instance served it.  A call served by the instance of a neighbouring
form fails item 0 with its own sentence, although the kernel's name and launch shape may be the same.

**A block whose calls several rows serve.**  A provider row may serve some call sites of its block and hand the others on
to the next row (``ProviderRow.sites``: a site without fields); the plan then holds one part per call site
(``Plan.at``, ``Plan.parts``).  Everything here that reads a row or a block of a call reads the part of that call's
site: its census entries, its form and its entry's facts.  So a block can be an exact kernel at one call site and a
fallback family at another, and both tables print one line per part, ``<block> at <call site>``.

**A kernel name proves nothing about a form.**  A generated kernel symbol is the kernel's name followed by the text of its
compile-time arguments, cut at a fixed length: two forms of one kernel can share a symbol, and they can share a launch shape
too.  So the form is compared on the objects (item 0), never read out of a name; the name and the launch shape (item 5) show
that the launch is the entry's and has the shape the entry states.

Where the profiler cannot run, or its records carry no launch arguments, nothing was observed: the check then says so and a
sample reports ``RAN ... (kernels not observed: <reason>)`` instead of ``PASS``.  A form that does not hold fails either way.

**A kernel of a library** has no entry that states its launch, and which of its kernels a call launches is the library's
choice by facts no row names: the row count, the tokens per sequence, the maximum length a paged attention kernel is told,
the library's own tuner.  Such a kernel is held by its name (the pattern of its id, which stands for the kernels the call
can launch: ``Kernel.variants``), by its count and by its place in the wiring order; its launch shape is not compared.  A
run prints the kernel the library launched on the block's own line of the check -- printed, never gated.  What is held of
such a row beyond that is the sample's own: the form it passes (item 0), the library's version (the adapter's), and the
block's output inside its band.

**A kernel module that a library names by a GPU class.**  A library can keep the kernels of one call in a module per GPU
class and launch, on a newer class, a kernel of the first class's module at some row counts and one of the newer class's
own at others.  The pattern of such an id names the module every class launches from, and the id says where the class
stands in a name (:data:`CLASS_MODULES`); the sites of a plan carry the class the plan states (``Site.cc``), and a
record is read on it (:func:`canonical`): the module of the plan's own class is that id's too, by the class's name
(:func:`class_module`), and the module of any other class is not.  No list of classes is kept.

**A recorded step.**  A session that records its decode step once and replays it traces a few steps a second time, as
replays, behind the steps launched from Python (``Traced.replayed``).  A replay runs no Python, so it has no call log and
is held to nothing a row states; it is held to the traced step launched from Python at the same place of the run
(:func:`recorded_step`): the sequence's own records -- those that carry its graph id -- are that step's kernels and
copies in its order, each with its name and launch shape, and behind them the step's own tail and nothing else: the
copy of the chosen ids and the position updates.  A launch that left the sequence, one more, two exchanged or another
launch shape fails with its sentence; records without a graph id are reported as not observed.

**What only a recording holds.**  An entry may initialise scratch of its own inside a recording, in front of its first
launch there: a launch the recorded step holds and the step launched from Python does not.  The adapter of that entry
states it (``recording_only`` of a block: :class:`RecordingOnly` -- the kernel by its name, how many, and what is
initialised, so that calls sharing it state it once), and it is held as stated, never left to a remainder: by its count
when the step is recorded (:func:`recorded_launches`), and under the kernel check at its place, in front of the first
exact launch of the call that states it (:func:`recorded_step`).  A launch no row states, a stated one that is missing,
one more of it, or one at another place fails with its sentence.

A session with a drafter traces whole steps of speculative decoding: the sites of such a step are, for every draft
pass, the drafter's wiring with the pass's number in the place of the layer (:func:`passes`), then the model's.

This module imports nothing beyond the standard library.
"""

from __future__ import annotations

import difflib
import functools
import hashlib
import json
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

RELATIONS = ("exact", "fallback", "host", "engine")
#: where the expected launch shape of an exact kernel comes from: the entry's own launch facts, or nowhere (the name alone)
SHAPE_SOURCES = ("", "entry")
PASS, FAIL, NOT_OBSERVED = "PASS", "FAIL", "NOT OBSERVED"


@dataclass(frozen=True)
class Kernel:
    """One census entry of a block: a kernel the block launches, or a family of kernels a fallback row launches."""

    id: str  # a canonical kernel id ("gdn_decode_fused") or, for a fallback or host entry, the id of a family ("pytorch")
    origin: str  # who compiled it, in the words of the provider column: "cuDNN FE" | "cuBLAS" | "PyTorch"
    #: one of RELATIONS.  ``engine``: the kernels of an operation whose engine plans its own launches for the shape of a call
    #: (the id names their family): which of them a call launches, and how many, is the operation's answer and never a
    #: fact of the row -- a call is held to at least one launch of the family, and their names and count are printed
    relation: str = "fallback"
    launches: Optional[int] = None  # per call of the block; None where the number is not a fact of the row (a chain of operators)
    shape: str = ""  # one of SHAPE_SOURCES
    #: an exact kernel of a library whose id stands for the kernels a call can launch, of which the library launches the one
    #: it chooses by facts no row names: a run prints the names it launched under the id (``Traced.details``)
    variants: bool = False

    def __post_init__(self):
        if self.relation not in RELATIONS or self.shape not in SHAPE_SOURCES:
            raise ValueError(f"census entry {self.id}: relation {self.relation!r} / shape source {self.shape!r} is not declared")
        if self.relation == "exact" and (not isinstance(self.launches, int) or self.launches < 1):
            raise ValueError(f"census entry {self.id}: an exact kernel states its launches per call")
        if self.relation != "exact" and (self.launches is not None or self.shape or self.variants):
            raise ValueError(f"census entry {self.id}: only an exact kernel states launches per call and a launch shape")


class Launch(NamedTuple):
    """One kernel launch or one copy as the profiler recorded it.  Times are milliseconds on the profiler's clock; a launch
    argument the record does not carry is ``None``."""

    name: str
    kind: str  # "kernel" | "copy"
    start: float
    end: float
    grid: Optional[Tuple[int, int, int]] = None
    block: Optional[Tuple[int, int, int]] = None
    shared_memory: Optional[int] = None
    registers: Optional[int] = None  # per thread: recorded, never compared (it moves with the compiler)
    graph: Tuple[int, int] = (0, 0)  # (graph id, graph node id): zero for a launch issued from Python
    bytes: Optional[int] = None  # of a copy
    #: the duration in microseconds as the trace holds it; ``end - start`` is the same time on a clock of milliseconds
    #: since the profiler's origin, where a double no longer holds the trace's last decimals.  ``None``: not read from a trace
    duration: Optional[float] = None

    @property
    def shape(self) -> tuple:
        return (self.grid, self.block, self.shared_memory)


class Call(NamedTuple):
    """One line of the call log: the block call ``(block, layer)`` at ``rows`` rows was served by ``instance``, which states
    ``form`` for the fields the provider row names."""

    block: str
    layer: int
    rows: int
    instance: str  # the entry instance, as the adapter names it; "" for a block without one
    form: tuple  # (field, value) pairs as the serving instance states them; () where nothing was passed


class Facts(NamedTuple):
    """What an entry states about its launch at one row count: the symbols of the kernels it has compiled for it, its form as
    plain data and its launch shape ``(grid, block, shared memory)``."""

    symbols: Tuple[str, ...]
    form: Mapping[str, object]
    shape: tuple


class RecordingOnly(NamedTuple):
    """Launches that a recorded step holds and the same step launched from Python does not, as the adapter of the block whose
    entry issues them states them (``recording_only`` of a block): an entry that keeps scratch per recording initialises
    it inside the recording, in front of its own first launch there."""

    what: str  # how a line names the launches
    kernel: str  # the pattern of the kernel's name, in both spellings: a node of the CUDA runtime (mangled) and a profiler record
    scratch: tuple  # what is initialised: calls of a step that state the same statement share its launches, issued once per recording
    launches: int  # how many: stated by the adapter with the rest, never a default


@dataclass
class Site:
    """One block call of a step in wiring order, with what is expected of it."""

    block: str
    layer: int
    kernels: Tuple[Kernel, ...]
    entry: str = ""  # what is called, as the table prints it
    form: tuple = ()  # the provider row's form
    facts: Optional[Facts] = None  # of an entry that states its launch
    wrong: str = ""  # why such an entry stated none: a wrong table
    site: str = ""  # the call site, for a block whose entry is called in several forms (``form`` and ``facts`` are this site's)
    recording: Tuple[RecordingOnly, ...] = ()  # what a recording of the step holds for this call beside its kernels
    # for a call that some steps make at another row count than ``facts`` is stated for: (rows, the entry's facts at them)
    at_rows: Tuple[Tuple[int, Facts], ...] = ()
    #: the compute capability of the GPU the site's plan states (``plan.facts.cc``), ``()`` for a site made without a plan:
    #: the class a record of the site's step is read on (:func:`canonical`)
    cc: Tuple[int, ...] = ()

    def facts_at(self, rows: Optional[int]) -> Optional[Facts]:
        """The entry's facts for a call of this site at ``rows`` rows: those stated for that row count where the site names
        some (``at_rows``), the site's own otherwise -- and for a call whose rows are not known (``None``)."""
        return next((facts for count, facts in self.at_rows if count == rows), self.facts)

    @property
    def name(self) -> str:
        return self.block if self.layer < 0 else f"{self.block} (layer {self.layer})"

    @property
    def row(self) -> str:
        """The block and, where its row names several, the call site: what a sentence about the row's form names."""
        return f"{self.block} at {self.site}" if self.site else self.block


# ---------------------------------------------------------------------------------------------------------- canonical ids
#: the ids whose kernels a library keeps in one module per GPU class, each with the head of such a kernel's name up to the
#: class its module is named by.  The id's pattern in :data:`FAMILIES` names the module that every class launches from; on
#: a GPU of another class a call can also launch a kernel of that class's own module, which :func:`class_module` names
#: from the compute capability a plan states
CLASS_MODULES = {"fi_mm_fp4": "kernel_cutlass_kernel_flashinfergemmkernelsdense_blockscaled_gemm_"}


def class_module(cc: Sequence[int]) -> str:
    """How a library names the kernel module of a GPU class: ``sm107`` for compute capability 10.7."""
    return f"sm{cc[0]}{cc[1]}"


#: kernel name -> canonical id, first match.  Symbols of cuDNN Frontend entries come first; then the kernels of other libraries
#: and of PyTorch that the blocks of this area launch.  A chain that gains an operator whose kernel no pattern names adds its
#: pattern in the same change: an unnamed kernel fails the kernel check by name.
FAMILIES: Tuple[Tuple[str, "re.Pattern"], ...] = (
    ("gdn_decode_fused", re.compile(r"^cudnn_kernel_cutlass_frost_gdn_decode_fused_")),
    ("gdn_verify_fused", re.compile(r"^cudnn_kernel_cutlass_frost_gdn_verify_fused_")),
    # the kernels of cuDNN Frontend's gated delta-rule forward over a whole call (the public operation's engine): every other
    # kernel of that family.  Which of them a call launches is the engine's plan for the call's shape
    ("gdn_forward", re.compile(r"^cudnn_kernel_cutlass_frost_gdn_")),
    # the gated RMSNorm + static 8-bit quantise of the rows of a prompt pass: one launch a call
    ("gated_norm_quant_prefill", re.compile(r"^cudnn_kernel_cutlass_frost_gated_norm_quant_prefill_")),
    # the forward kernels of cuDNN Frontend's causal conv over the tokens of a call (the public operation's route): the native
    # bulk kernels or SE's packed and dense forward kernels, whichever the operation chooses for the call, the GPU class and
    # the channel count
    (
        "causal_conv1d",
        re.compile(
            r"causal_conv1d_bulk_(?:vec8_)?fwd_kernel"
            r"|^cudnn_kernel_cutlass_(?:packed_(?:validate_empty|final_state|forward(?:_tma|_tiled|_register|_short(?:_prefetch)?)?)"
            r"|causal_conv1d_fwd_n(?:cw|wc)|nwh_fwd_pipeline3?|nwh_wide_shared)_"
        ),
    ),
    # the kernels of cuDNN Frontend's batch-invariant multiply on quantised operands with scalar or block scales and on bf16
    # operands without one (the engine that serves a matmul graph under the numerical note BATCH_INVARIANT).  A name carries
    # the tile of its multiply, never the rows or the weight of a call: which of them a call launches is the engine's plan for the call's shape
    ("batch_invariant_gemm", re.compile(r"^cudnn_kernel_cutlass_kernel_cudnngemmbatch_invariant_quantizedkernel(?:Scaled)?BlockGemm_")),
    # the fold of that multiply.  Where the engine's plan for a call's shape splits the input width over a workspace, its
    # kernel writes one fp32 partial per chunk and this kernel adds them in the order of the chunks and writes the output:
    # one launch more of the call, behind the multiply's.  The name carries the chunk count and the fp32 partials the
    # kernel reads.  It is a kernel of that engine and no member of its family (``ENGINE_PARTS``)
    ("batch_invariant_fold", re.compile(r"^cudnn_kernel_cutlass__fold_\d+_tensorptrf32_gmem_")),
    ("gate_quant", re.compile(r"^cudnn_kernel_cutlass_frost_attention_gate_quant_")),
    ("gate_row_quant", re.compile(r"^cudnn_kernel_cutlass_frost_attention_gate_row_quant_")),
    ("add_norm_quant", re.compile(r"^cudnn_kernel_cutlass_frost_add_rms_norm_quant_")),
    ("norm_pair_quant", re.compile(r"^cudnn_kernel_cutlass_frost_norm_pair_quant_")),
    ("fp8_projection", re.compile(r"^cudnn_kernel_cutlass_frost_fp8_projection_decode_")),
    ("swiglu_fp4", re.compile(r"^cudnn_kernel_cutlass_frost_swiglu_fp4_dec_")),
    ("attention_prepare", re.compile(r"^cudnn_kernel_cutlass_frost_attn_prep_")),
    ("row_quantize_fp4", re.compile(r"^cudnn_kernel_cutlass_frost_row_quantize_fp4_")),
    ("row_quantize_fp8", re.compile(r"^cudnn_kernel_cutlass_frost_row_quantize_fp8_")),
    ("row_argmax", re.compile(r"^cudnn_kernel_cutlass_frost_row_argmax_")),
    # the kernels of one call of ``cudnn.GatedAttentionBlockFwd`` in its EXTEND form with 8-bit projections: the block states
    # no symbols, so each of its stages is held by the head of its kernel's name (a host test reads the head of the block's
    # own four from the line of their module that sets it) -- the multiply of the two projections,
    # the norm and rotation of queries and keys, the write of the chunk's keys and values into the pool, the attention's
    # setup and the attention, the gate, the 8-bit cast of the gated output
    ("attention_block_fp8_matmul", re.compile(r"^cudnn_kernel_cutlass_frost_sm\d+_matmul_")),
    ("attention_block_qk_norm_rope", re.compile(r"^cudnn_kernel_cutlass_frost_qk_norm_rope_")),
    ("attention_block_cache_write", re.compile(r"^cudnn_kernel_cutlass_frost_cache_write_")),
    ("attention_block_attention_setup", re.compile(r"^cudnn_kernel_cutlass_build_thd_meta_o_descs_")),
    ("attention_block_attention", re.compile(r"^cudnn_kernel_cutlass__kernel_TensorMapswizzle")),
    ("attention_block_gate", re.compile(r"^cudnn_kernel_cutlass_frost_elementwise_gate_")),
    ("attention_block_quantize_fp8", re.compile(r"^cudnn_kernel_cutlass_frost_quantize_fp8_")),
    ("cudnn_fe", re.compile(r"^cudnn_kernel_cutlass_frost_")),  # a kernel of cuDNN Frontend that no entry above names: never a family member
    # FlashInfer's multiplies on the stored formats.  The 4-bit multiply launches one of the kernel classes of a module the
    # library names by a GPU class, and the kernel class is in the name, behind what the pattern holds: the module of
    # compute capability 10.0, of which every 10.x class launches a kernel (its two kernel classes).  On another class a
    # call can launch a kernel of that class's own module instead -- on 10.7 from 33 rows -- and that module is the id's
    # where a record is read on the class (``CLASS_MODULES``, ``canonical``).  The 8-bit multiply is served by the kernel the library
    # chooses among its own: a cuBLASLt kernel of 8-bit operands, or the library's own CUTLASS multiply, whose name the
    # profiler leaves mangled -- of that one the name must carry what the call launches: the SM100 mainloop on tensor-core
    # multiplies and E4M3 operands (another CUTLASS multiply is no member).  Both stand in front of the family they would
    # otherwise fall to
    ("fi_mm_fp4", re.compile("^" + CLASS_MODULES["fi_mm_fp4"] + class_module((10, 0)))),
    (
        "cublaslt_fp8_gemm",
        re.compile(r"^nvjet_sm\d+_qq|^_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalI\w*MainloopSm100TmaUmmaWarpSpecializedI\w*NS_12float_e4m3_tE"),
    ),
    # FlashInfer's paged decode attention on bf16 queries, keys and values of head width 256 in pages of 64, causal: the head of
    # the kernel's name carries what the declared call launches (the data types, the head width, the paging, the page).  What
    # stands behind it is the variant the library chooses by the run's maximum length, the sequences, the tokens per sequence
    # and the GPU: the pattern never names one
    ("fi_decode_attention", re.compile(r"^fmhaSm\d+[a-z]Kernel_QkvBfloat16OBfloat16H256PagedKvCausalP64")),
    # ``torch.index_select`` launches one of three kernels, by the number of rows it gathers and the size of a table row: the
    # small-index kernel up to 16 rows, and from 17 the large-index kernel or PyTorch's vectorized gather (seen on a bf16
    # table of 5120 columns with int32 ids)
    ("embedding_gather", re.compile(r"\bat::native::(?:\(anonymous namespace\)::)?(?:indexSelect(?:Small|Large)Index|vectorized_gather_kernel)<")),
    # cuBLAS's kernels, by what a name holds of the library: its name (the kernel's own, or a parameter type's), the head of a
    # cuBLASLt kernel, a CUTLASS multiply of the library, a multiply named by a GPU generation -- and ``dgemm_largek``, the
    # library's double-precision multiply whose name holds none of these: the fp64 multiply of a reference chain launched it
    # at six rows on compute capability 12.1 (the first pass of a drafter on reference chains behind a verify step)
    ("cublas", re.compile(r"cublas|^nvjet_|\bcutlass::Kernel2?<cutlass_|^(?:maxwell|volta|ampere)_\w*gem[mv]|\bdgemm_largek<", re.IGNORECASE)),
    ("pytorch", re.compile(r"\bat::native::|\(anonymous namespace\)::(?:softmax_warp_forward|elementwise_kernel_with_index)<")),
)
#: a kernel with an id of its own that is also a member of a family.  Where a plan has an exact row for it, every launch of
#: it in a step is held against that row (a chain that launched the same kernel would count as an extra launch: no chain of
#: this area does -- the embedding is the one ``index_select`` of a step, and a chain that gathers rows indexes its tensor,
#: which is another kernel of PyTorch); where it has none, the kernel counts as its family's
FAMILY_OF = {"embedding_gather": "pytorch", "cublaslt_fp8_gemm": "cublas"}
FAMILY_IDS = ("cublas", "pytorch")
#: what a call of an operation with an engine of its own may launch beside the kernels of ITS engine's family (the ids of
#: its ``engine`` entries) and the families its row declares: the kernels of cuDNN Frontend that no entry names -- what
#: an engine launches around its own.  The family of another operation's engine is no member: a call that launches it fails
ENGINE_AROUND = "cudnn_fe"
#: the kernels an engine launches that are its own and no member of its family, by the engine's id.  In a call of a block that
#: declares the engine they are the call's, beside the family's and never in its place: the call still launches a kernel
#: of the family, so one of these alone fails it by the engine's name.  In any other call they fail by the call's name
ENGINE_PARTS = {"batch_invariant_gemm": ("batch_invariant_fold",)}
COPY = "copy"
#: a copy is a record of the profiler's copy or fill categories -- or, for the copy node of a replayed launch graph that was
#: captured before the process's first profiler pass, a kernel record of this name
COPY_NODE = re.compile(r"^memcpy\d+_post$")
HOST_READ = "Memcpy DtoH"
#: the bytes of the host read that ends a block call of a traced prompt pass (:func:`split_calls`): a size no read of a
#: block's own has -- an index, a length or a value is a multiple of four bytes, a flag one byte
CALL_MARK_BYTES = 7


def copy_name(name: str) -> bool:
    """Whether a record's name is a copy's, in either spelling."""
    return name.startswith(("Memcpy", "Memset")) or bool(COPY_NODE.match(name))


@functools.lru_cache(maxsize=None)
def _kernel_id(name: str, cc: tuple = ()) -> str:
    """:func:`canonical` of a kernel record of this name on a GPU of compute capability ``cc``.  The id is a function of the
    name and the class alone, so the patterns are
    searched once per distinct name of the process and the answer is kept -- of a kernel's name, nothing of a prompt: a
    traced prompt pass repeats a few dozen names over hundreds of thousands of records, and its check asks the id of each
    record up to four times.  The kept answers outlive a replacement of :data:`FAMILIES` or :data:`COPY_NODE`: code that
    replaces either (a test with stand-ins for the patterns) asks names of its own or drops them
    (``_kernel_id.cache_clear()``)."""
    if COPY_NODE.match(name):
        return COPY
    for kernel_id, pattern in FAMILIES:
        if pattern.search(name):
            return kernel_id
        if cc and kernel_id in CLASS_MODULES and name.startswith(CLASS_MODULES[kernel_id] + class_module(cc)):
            return kernel_id  # a kernel of the module the library names by this class
    return ""


def canonical(record: Launch, cc: Sequence[int] = ()) -> str:
    """The canonical id of a record: ``"copy"`` for a copy, the id of the first pattern of :data:`FAMILIES` that names the
    kernel, ``""`` for a kernel no pattern names.  ``cc``: the compute capability of the GPU the record is of (``Site.cc``
    of the step's sites: :func:`plan_class`).  On it an id of :data:`CLASS_MODULES` also names the kernels of the module
    the library names by that class, at the id's own place in the order; without it the patterns alone are read."""
    return COPY if record.kind == COPY else _kernel_id(record.name, tuple(cc))


def plan_class(sites: Sequence[Site]) -> Tuple[int, ...]:
    """The compute capability the plan of ``sites`` states (``Site.cc``: :func:`expected` puts it on every site), ``()`` for
    sites made without a plan: what the records of a step of these sites are read on (:func:`canonical`)."""
    return next((site.cc for site in sites if site.cc), ())


# ---------------------------------------------------------------------------------------------------------- the trace
_SKIP = re.compile(r"[\s,]*")
_RECORDS = {"kernel": "kernel", "gpu_memcpy": COPY, "gpu_memset": COPY}


def trace_events(path: str, chunk: int = 1 << 20) -> Iterator[dict]:
    """The events of an exported profiler trace (``torch.profiler``'s ``export_chrome_trace``: one JSON object with a
    ``traceEvents`` array), one at a time.  The file is read in chunks and never held as a whole: it grows with the launches
    of a step (32 steps of a two-layer model: about 30 MB).  ``ValueError`` for a file that is not such a trace or ends
    inside an event."""
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as trace:
        buffer, position = trace.read(chunk), -1
        while position < 0:
            key = buffer.find('"traceEvents"')
            position = buffer.find("[", key) if key >= 0 else -1
            if position < 0:
                more = trace.read(chunk)
                if not more:
                    raise ValueError("the exported trace has no traceEvents array")
                buffer = (buffer[key:] if key >= 0 else buffer[-16:]) + more
        position += 1
        while True:
            position = _SKIP.match(buffer, position).end()
            if position < len(buffer) and buffer[position] == "]":
                return
            try:
                if position >= len(buffer):
                    raise ValueError("the buffer ends between two events")
                event, end = decoder.raw_decode(buffer, position)
            except ValueError:  # the buffer ends inside an event (json.JSONDecodeError is a ValueError), or between two
                more = trace.read(chunk)
                if not more:
                    raise ValueError("the exported trace ends inside its traceEvents array") from None
                buffer, position = buffer[position:] + more, 0
                continue
            position = end
            if isinstance(event, dict):
                yield event


def _triple(value) -> Optional[Tuple[int, int, int]]:
    return tuple(int(v) for v in value) if isinstance(value, (list, tuple)) and len(value) == 3 else None


def _integer(value) -> Optional[int]:
    return None if value is None else int(value)


def read_trace(path: str, chunk: int = 1 << 20) -> List[Launch]:
    """The kernel and copy records of an exported profiler trace, in start order.  Every other record of the trace (the
    runtime's calls, flow arrows, metadata) is passed over."""
    names: Dict[str, str] = {}  # one string per distinct name: a traced pass repeats a few dozen names thousands of times
    records = []
    for event in trace_events(path, chunk):
        kind = _RECORDS.get(event.get("cat"))
        if kind is None:
            continue
        arguments = event.get("args") or {}
        name = str(event.get("name", ""))
        start = float(event.get("ts", 0.0)) / 1e3
        records.append(
            Launch(
                names.setdefault(name, name),
                kind,
                start,
                start + float(event.get("dur", 0.0)) / 1e3,
                _triple(arguments.get("grid")),
                _triple(arguments.get("block")),
                _integer(arguments.get("shared memory")),
                _integer(arguments.get("registers per thread")),
                (int(arguments.get("graph id") or 0), int(arguments.get("graph node id") or 0)),
                _integer(arguments.get("bytes")),
                float(event.get("dur", 0.0)),
            )
        )
    records.sort(key=lambda record: record.start)
    return records


def split_steps(records: Sequence[Launch]) -> Tuple[List[List[Launch]], List[Launch]]:
    """``(steps, rest)``: a step ends with its host read, the record of a device-to-host copy, which is the last record of
    its list; records after the last host read belong to no step."""
    steps, current = [], []
    for record in records:
        current.append(record)
        if record.name.startswith(HOST_READ):
            steps.append(current)
            current = []
    return steps, current


def split_calls(records: Sequence[Launch], mark: int = CALL_MARK_BYTES) -> Tuple[List[List[Launch]], List[Launch], bool]:
    """``(calls, rest, sized)`` of the records of a traced prompt pass, whose every block call is ended by a host read of
    ``mark`` bytes (the check's own, behind the block): the records of each call in order, the read excluded; the
    records behind the last such read -- what the pass itself launches behind its last block call --; and whether
    the host reads of the trace carry their size.  Where they do, a host read of another size is a record of the
    call it stands in -- a block that reads the device shows there -- and where none does, every host read ends a
    call.  What the pass launches between two block calls stands in front of the later call's records."""
    reads = [record for record in records if record.name.startswith(HOST_READ)]
    sized = bool(reads) and all(record.bytes is not None for record in reads)
    calls, current = [], []
    for record in records:
        if record.name.startswith(HOST_READ) and (not sized or record.bytes == mark):
            calls.append(current)
            current = []
        else:
            current.append(record)
    return calls, current, sized


def _engine_parts(engine) -> set:
    """The ids of the kernels the engines ``engine`` (ids) launch beside their families (:data:`ENGINE_PARTS`)."""
    return {part for kernel_id in engine for part in ENGINE_PARTS.get(kernel_id, ())}


@dataclass
class TracedPass:
    """One traced prompt pass against the plan of the pass, call by call: the kernel check of a pass.

    A pass is one launch sequence without a host read, so the traced pass ends every block call with a read of its own
    (:func:`split_calls`) and each call's records are held to the census entries of ITS block, by its place in the
    wiring (``sites``: :func:`expected` on the pass's plan):

    * every kernel is one a pattern names, and belongs to the call: an ``exact`` kernel of the block in its count, a
      family the block declares, or -- in a call of a block with an ``engine`` entry -- a kernel of cuDNN Frontend that
      no decode entry names;
    * the ``exact`` kernels of a call are launched in the order of the block's row, each as often as the row says (a
      kernel the row names twice is counted over both), and nothing stands between the first of them and the last:
      no other kernel and no copy.  What a call launches in front of the first and behind the last is of a family
      its row declares beside them, as in every other call;
    * a block with an ``engine`` entry launched at least one kernel of that family.  Which kernels and how many is the
      operation's plan for the call and is printed, never gated.  A kernel such an engine launches beside its family
      (:data:`ENGINE_PARTS`: the fold of the batch-invariant multiply) is the call's where its block declares that
      engine, and stands in for no kernel of the family;
    * a kernel of cuDNN Frontend in a call whose block declares none fails by the call's name;
    * what the pass itself launches behind its last block call (``tail``: the copy of the last row of every sequence
      into the state's buffer, a kernel of PyTorch's where the rows are not one block of memory) is PyTorch's own:
      a kernel there that no pattern names, or one of another family, fails.

    The launch shape of no kernel is compared: no row of a pass states one.  Where the records cannot be had, or the
    host reads do not cut them into the calls of the wiring, nothing was observed and the check says why."""

    sites: List[Site]
    calls: List[List[Launch]] = field(default_factory=list)
    missing: str = ""  # why there are no records, or why they are not the calls of the pass
    tail: List[Launch] = field(default_factory=list)  # the records behind the last ended call: the pass's own

    @classmethod
    def of(cls, sites: Sequence[Site], records: Sequence[Launch], missing: str = "") -> "TracedPass":
        sites = list(sites)
        if not records:
            return cls(sites, [], missing or "the profiler recorded no kernel activity on this GPU")
        calls, rest, sized = split_calls(records)
        if len(calls) != len(sites):
            how = "" if sized else " (the records carry no copy sizes: every host read was taken as the end of a call)"
            return cls(sites, [], f"the records show {len(calls)} ended block calls for the {len(sites)} calls of a pass{how}")
        return cls(sites, calls, tail=list(rest))

    def launched(self, index: int) -> Counter:
        """Of call ``index``: the names of the cuDNN Frontend kernels it launched, with their counts -- the engine's own and
        what the engine launches around them: what the lines of :meth:`details` print."""
        engine = {kernel.id for kernel in self.sites[index].kernels if kernel.relation == "engine"}
        cc = plan_class(self.sites)
        own = (*engine, *_engine_parts(engine), ENGINE_AROUND)
        return Counter(record.name for record in self.calls[index] if record.kind != COPY and engine and canonical(record, cc) in own)

    def engine_launches(self, index: int) -> int:
        """Of call ``index``: its launches of the kernels of its block's ``engine`` entries, all of them together -- not
        of any other kernel of cuDNN Frontend.  A count: a block with two such entries can reach it with the kernels
        of one alone, so it does not say that the call holds (:meth:`engines_launched`)."""
        engine = {kernel.id for kernel in self.sites[index].kernels if kernel.relation == "engine"}
        cc = plan_class(self.sites)
        return sum(record.kind != COPY and canonical(record, cc) in engine for record in self.calls[index])

    def engines_launched(self, index: int) -> bool:
        """Whether call ``index`` launched a kernel of EVERY ``engine`` entry of its block: what the verdict asks of the
        call (:meth:`judge`), and what the first line counts a call by."""
        engine = {kernel.id for kernel in self.sites[index].kernels if kernel.relation == "engine"}
        cc = plan_class(self.sites)
        return engine <= {canonical(record, cc) for record in self.calls[index]}

    def judge(self) -> Tuple[str, List[str]]:
        """``(PASS | FAIL | NOT OBSERVED, sentences)``: one sentence per call that does not hold, by its name."""
        wrong = [f"{site.name}: {site.wrong}" for site in self.sites if site.wrong]
        if not self.calls:
            return (FAIL if wrong else NOT_OBSERVED), wrong
        cc = plan_class(self.sites)  # the GPU class the pass's plan states: what a kernel's name is read on
        for index, site in enumerate(self.sites):
            planned = [kernel.id for kernel in site.kernels if kernel.relation == "exact" for _ in range(kernel.launches)]  # in the row's order
            exact = Counter(planned)  # a kernel the row names twice: its launches over both
            engine = {kernel.id for kernel in site.kernels if kernel.relation == "engine"}
            parts = _engine_parts(engine)  # what those engines launch beside their families: the call's, never in a family's place
            families = {kernel.id for kernel in site.kernels if kernel.relation in ("fallback", "host")}
            found: Counter = Counter()
            ids = [canonical(record, cc) for record in self.calls[index]]
            for record, kernel_id in zip(self.calls[index], ids):
                if kernel_id == COPY:
                    continue
                found[kernel_id] += 1
                if not kernel_id:
                    wrong.append(f"{site.name}: launched a kernel that no pattern names: {_short(record.name)}")
                elif kernel_id in exact or kernel_id in engine or kernel_id in parts or (engine and kernel_id == ENGINE_AROUND):
                    continue
                elif kernel_id in families or FAMILY_OF.get(kernel_id) in families:
                    continue
                else:
                    wrong.append(f"{site.name}: launched {kernel_id} ({_short(record.name)}), which the row of its block does not declare")
            for kernel_id, launches in exact.items():
                if found[kernel_id] != launches:
                    wrong.append(f"{site.name}: {found[kernel_id]} launches of {kernel_id} where a call makes {launches}")
            at = [position for position, kernel_id in enumerate(ids) if kernel_id in exact]
            if planned and Counter(ids[position] for position in at) == exact:  # the counts hold: the order, and what stands between
                first = next((n for n, position in enumerate(at) if ids[position] != planned[n]), None)
                if first is not None:
                    wrong.append(
                        f"{site.name}: the exact launches of the call are not in the order of its row: launch {first + 1} of {len(planned)} is "
                        f"{ids[at[first]]} ({_short(self.calls[index][at[first]].name)}), the row has {planned[first]} there"
                    )
                for position in range(at[0] + 1, at[-1]):
                    if ids[position] not in exact:
                        record = self.calls[index][position]
                        what = "a copy" if ids[position] == COPY else f"a launch of {ids[position] or 'a kernel that no pattern names'}"
                        wrong.append(f"{site.name}: {what} ({_short(record.name)}) between the exact launches of the call: nothing may stand between them")
            for kernel_id in engine:
                if not found[kernel_id]:
                    wrong.append(f"{site.name}: no kernel of {site.entry} was launched ({kernel_id}: none among {sum(found.values())} launches)")
        for record in self.tail:  # behind the last block call the pass writes its last rows into the state: PyTorch's own, by name
            if record.kind == COPY or COPY_NODE.match(record.name):
                continue
            kernel_id = canonical(record, cc)
            if not kernel_id:
                wrong.append(f"behind the last block call: launched a kernel that no pattern names: {_short(record.name)}")
            elif kernel_id != "pytorch" and FAMILY_OF.get(kernel_id) != "pytorch":
                wrong.append(f"behind the last block call: launched {kernel_id} ({_short(record.name)}), which is no block's and not PyTorch's")
        return (FAIL if wrong else PASS), wrong

    def summary(self) -> str:
        """The first line of the check: what was traced and held."""
        if not self.calls:
            return f"of a prompt pass not observed: {self.missing}"
        engines = [index for index, site in enumerate(self.sites) if any(kernel.relation == "engine" for kernel in site.kernels)]
        launches = sum(sum(record.kind != COPY for record in call) for call in self.calls)
        text = f"of a prompt pass: {len(self.calls)} block calls with {launches} launches, each call's held to the row of its block by name"
        several = sum(sum(kernel.launches for kernel in site.kernels if kernel.relation == "exact") > 1 for site in self.sites)
        if several:  # a call of several exact kernels: their order, and that nothing stands between them
            text += f"; the exact kernels of {several} call{'s' if several != 1 else ''} of several held in the order of their row, with nothing between them"
        if engines:
            served = sum(self.engines_launched(index) for index in engines)
            text += f"; {served} of {len(engines)} calls of an operation with an engine of its own launched its kernels"
        behind = sum(record.kind != COPY and not COPY_NODE.match(record.name) for record in self.tail)
        if behind:
            text += f"; {behind} launch{'es' if behind != 1 else ''} of the pass's own behind its last call, held to PyTorch's families"
        return text

    def details(self) -> List[str]:
        """What the operations with an engine of their own launched, per block: printed, never gated.  The calls of a block
        that launched the same kernels the same number of times share a line."""
        lines = []
        by_block: Dict[str, Dict[tuple, List[int]]] = {}
        for index, site in enumerate(self.sites):
            if self.calls and any(kernel.relation == "engine" for kernel in site.kernels):
                by_block.setdefault(site.block, {}).setdefault(tuple(sorted(self.launched(index).items())), []).append(site.layer)
        for block, forms in by_block.items():
            first = next(site for site in self.sites if site.block == block)
            engines = sum(kernel.relation == "engine" for kernel in first.kernels)
            who = first.entry.split(" ")[0] if engines == 1 else f"its {engines} operations with an engine of their own"
            for names, layers in forms.items():
                where = f"layer{'s' if len(layers) != 1 else ''} {', '.join(str(layer) for layer in layers[:8])}{', ...' if len(layers) > 8 else ''}"
                total = sum(count for _, count in names)
                lines.append(f"{block} ({where}): {who} launched {total} kernel{'s' if total != 1 else ''} of cuDNN Frontend a call (printed, not gated)")
                lines += [f"  {count} x {_short(name)}" for name, count in names]
        return lines


# ---------------------------------------------------------------------------------------------------------- the plan's side
def call_sites(model) -> Tuple[str, ...]:
    """The call site of every call of ``model.wiring()``, as the family names it (``model.sites()``): ``""`` for a call of a
    block that is called in one form everywhere, and for every call of a model that names no sites."""
    wiring = tuple(model.wiring())
    named = getattr(model, "sites", None)
    sites = tuple(named()) if callable(named) else ("",) * len(wiring)
    if len(sites) != len(wiring):
        raise ValueError(f"the model names {len(sites)} call sites for the {len(wiring)} calls of its wiring")
    return sites


def _part(plan, block: str, site: str = "") -> tuple:
    """``(row, block)`` of what serves the call of ``block`` at ``site`` in ``plan`` (``Plan.at``): the block's own row and
    block, or -- where several rows serve its calls by call site -- those of that site."""
    at = getattr(plan, "at", None)
    return at(block, site) if callable(at) else (plan.rows[block], plan[block])


def _parts(plan) -> list:
    """``(label, block name, call site, row, block)`` of everything that serves ``plan`` (``Plan.parts``): one per block,
    and one per call site of a block whose calls several rows serve."""
    parts = getattr(plan, "parts", None)
    return parts() if callable(parts) else [(name, name, "", plan.rows[name], block) for name, block in plan.items()]


def expected(plan, model, rows: Optional[int] = None) -> List[Site]:
    """The block calls of one step in the model's wiring order (``model.wiring()``), each with its block's census entries, the
    provider row's form at that call site (``ProviderRow.site_form``) and -- for an entry that states its launch -- the entry's
    facts there at ``rows`` (default: the plan's sequences x tokens).  The row and the block are those of the call's site
    (``Plan.at``): where several rows serve the calls of a block, each call has the census entries of its own row.  An entry that declines to state them for a row count
    its row claims, or a call site the row has no form for, is recorded on the site (``wrong``): the check then fails,
    because the table is wrong.  A block that states what a recording of the step holds beside its kernels
    (``recording_only``) is asked for it at the same rows (``Site.recording``).  Where ``rows`` is left out and the plan
    holds a block that is called with another count of tokens per sequence than its own (``Plan.tokens_of``: the head of
    a prompt pass), that block's entry is asked at the rows of its own calls.  A block whose launches follow what the plan
    puts in front of it states its census entries for the plan (``kernels_in(plan)``: the library's 4-bit multiply behind
    a reference chain brings the chain's block scales into its layout by a launch of PyTorch's).  Every site carries the
    compute capability the plan states (``Site.cc``): the class the records of its step are read on."""
    asked, called_with = rows, getattr(plan, "tokens_of", None)
    stated: Dict[Tuple[str, str], Tuple[tuple, Optional[Facts], str, tuple]] = {}
    cc = tuple(getattr(getattr(plan, "facts", None), "cc", ()))  # the GPU class the plan states: every site carries it
    sites = []
    for (name, layer), at in zip(model.wiring(), call_sites(model)):
        rows = plan.sequences * (called_with(name) if callable(called_with) else plan.tokens) if asked is None else asked
        unserved = ""
        try:
            row, block = _part(plan, name, at)  # of this call's site, for a block whose calls several rows serve
        except ValueError as error:  # a call site no row of the block names: the block as a whole, and the table is wrong
            row, block, unserved = plan.rows[name], plan[name], str(error)
        if (name, at) not in stated:
            form, facts, wrong = (), None, unserved
            try:
                form = () if wrong else tuple(row.site_form(at))
            except ValueError as error:
                wrong = str(error)
            if not wrong and any(kernel.shape == "entry" for kernel in block.kernels):
                try:
                    facts = block.launch_facts(rows, at) if at else block.launch_facts(rows)
                except (ValueError, NotImplementedError) as error:
                    wrong = str(error)
                if facts is None and not wrong:
                    wrong = "the adapter states no launch facts"
            only, states = (), getattr(block, "recording_only", None)
            if not wrong and callable(states):
                try:
                    only = tuple(states(rows, at) if at else states(rows))
                except (ValueError, NotImplementedError) as error:
                    wrong = str(error)
            stated[(name, at)] = (form, facts, wrong, only)
        form, facts, wrong, only = stated[(name, at)]
        in_plan = getattr(block, "kernels_in", None)  # a block whose launches follow the block that hands it its operand
        kernels = tuple(in_plan(plan)) if callable(in_plan) else tuple(block.kernels)
        sites.append(Site(name, layer, kernels, block.entry, form, facts, wrong, at, only, cc=cc))
    return sites


def recording_only(sites: Sequence[Site]) -> List[Tuple[int, RecordingOnly]]:
    """What a recording of the step of ``sites`` holds beside the step's own launches: ``(index of the site, the launches)``
    in wiring order, every statement once -- at the first site that makes it, in front of whose first exact launch the
    recording holds them."""
    seen, found = set(), []
    for index, site in enumerate(sites):
        for launch in site.recording:
            if launch not in seen:
                seen.add(launch)
                found.append((index, launch))
    return found


def recorded_launches(nodes: Sequence[Tuple[str, str]], sites: Sequence[Site], copies: int = 1, updates: int = 3) -> Tuple[dict, List[str]]:
    """What a recorded launch sequence holds, held against the plan: ``nodes`` are ``(kind, kernel name)`` of every node of
    the sequence as the CUDA runtime states it (kind ``"kernel"``, ``"copy"``, ``"fill"``), ``sites`` the block calls of the
    step it records (:func:`expected`), ``copies`` and ``updates`` the launches the recorded step makes behind its blocks:
    the copy of the chosen ids and the adds that move the position on.

    Held, kernel by kernel: every exact kernel of the plan that is not PyTorch's own -- the entries' and a library's,
    whose names a node carries as the patterns of :data:`FAMILIES` read them on the GPU class of the plan -- is in the sequence as often as the
    plan launches it in a step.  A block that left the sequence, or is in it twice, fails by its kernel's id.  PyTorch's
    own kernels are stated by a node under names these patterns do not read, so they are counted together: the plan's
    exact ones (the lookup), the token choice -- whose launches no row states --, and the copies and updates; what is
    left of them for the token choice must be at least one launch.  What the sites state that only a recording holds
    (:func:`recording_only`) is not left to that remainder: its kernel is counted by the name the statement gives, and
    the sequence holds exactly the stated launches of it -- none missing, none more.  The count is of the whole
    sequence, for all statements that name one kernel together: a recorded step holds no other launch of that name.

    Returns ``(counts, sentences)``: ``launches`` (all nodes), ``held`` (the launches held kernel by kernel), ``lookup``,
    ``recording_only``, ``token_choice``, ``copies``, ``updates``; and one sentence per kernel that is not there as
    planned -- none where the sequence holds the plan's launches."""
    planned: Dict[str, int] = {}
    own = 0  # the plan's exact launches of PyTorch's own kernels
    for site in sites:
        for kernel in site.kernels:
            if kernel.relation != "exact":
                continue
            if kernel.origin == "PyTorch":
                own += kernel.launches
            else:
                planned[kernel.id] = planned.get(kernel.id, 0) + kernel.launches
    cc = plan_class(sites)
    found = Counter(canonical(Launch(name, "kernel", 0.0, 0.0), cc) for kind, name in nodes if kind == "kernel")
    sentences = [
        f"the recorded sequence holds {found.get(kernel_id, 0)} launch{'es' if found.get(kernel_id, 0) != 1 else ''} of {kernel_id}, the plan {count}"
        for kernel_id, count in planned.items()
        if found.get(kernel_id, 0) != count
    ]
    stated: Dict[str, int] = {}  # the kernel's pattern -> the launches the rows state of it for a recording
    named: Dict[str, List[str]] = {}  # and what those rows call them
    for _, launch in recording_only(sites):
        stated[launch.kernel] = stated.get(launch.kernel, 0) + launch.launches
        named.setdefault(launch.kernel, []).append(launch.what)
    for kernel, count in stated.items():
        have = sum(kind == "kernel" and bool(re.search(kernel, name)) for kind, name in nodes)
        if have != count:
            what = " and ".join(dict.fromkeys(named[kernel]))
            sentences.append(f"the recorded sequence holds {have} launch{'es' if have != 1 else ''} of {what}, the plan's rows state {count} for a recording")
    held, only = sum(planned.values()), sum(stated.values())
    chosen = len(nodes) - held - own - only - copies - updates
    if not sentences and chosen < 1:
        beside = ", what only a recording holds" if only else ""
        sentences.append(
            f"the recorded sequence holds {len(nodes)} launches and the plan's blocks{beside}, the copy of the chosen ids and the position updates are "
            f"{held + own + only + copies + updates}: none is left for the token choice"
        )
    return {
        "launches": len(nodes),
        "held": held,
        "lookup": own,
        "recording_only": only,
        "token_choice": chosen,
        "copies": copies,
        "updates": updates,
    }, sentences


#: what the loop of speculative decoding launches behind the last pass of a step, in front of the verify step: the window --
#: the passes' proposals side by side, then the token the run kept last in front of them --, concatenations of PyTorch's
#: own on the device.  They are the loop's host path and no block's.  Where the last call of a pass, its token choice, is a
#: chain, the row declares PyTorch's kernels in that place itself; where it is an exact kernel, its site of the LAST pass
#: carries this entry beside it (:func:`passes`): the window is listed there, and behind no earlier pass
WINDOW = Kernel("pytorch", "PyTorch", "host")


def passes(plan, drafter, count: int, first=None) -> List[Site]:
    """The block calls of the ``count`` draft passes of a step of speculative decoding, in the order a step makes them: the
    wiring of one pass (:func:`expected` on the drafter's plan) once per pass, with the pass's number, from 0, in the place
    of the layer.  The sites of such a step are these and then the model's.

    Behind the last pass the loop forms the window of the verify step (:data:`WINDOW`).  Its launches stand between the
    last call of that pass and the model's lookup, which is an exact kernel; where that last call declares exact kernels
    alone, no row would declare them, so its site carries the loop's host path -- in the last pass alone.

    ``first``: the drafter's plan at the rows of a verify step.  Behind such a step the body of pass 0 -- its first
    ``drafter.body_calls()`` calls -- runs at those rows, and behind the prompt at the rows of ``plan``; every other call of
    a step's passes runs at the rows of ``plan``.  Those sites of pass 0 then carry what the entry states at the rows of
    ``first`` beside its facts at the rows of ``plan`` (``Site.at_rows``), and a traced call is held to the facts of the
    rows it logged (:func:`compare`).  An entry that states no launch at those rows is a wrong table there (``wrong``)."""
    one = expected(plan, drafter)
    sites = [replace(site, layer=index) for index in range(count) for site in one]
    if sites and all(kernel.relation == "exact" for kernel in sites[-1].kernels):
        sites[-1] = replace(sites[-1], kernels=(*sites[-1].kernels, WINDOW))
    if first is None or first is plan or not count:
        return sites
    rows = first.sequences * first.tokens
    for index, site in enumerate(expected(first, drafter)[: drafter.body_calls()]):
        if site.wrong:
            sites[index] = replace(sites[index], wrong=sites[index].wrong or site.wrong)
        elif site.facts is not None:
            sites[index] = replace(sites[index], at_rows=((rows, site.facts),))
    return sites


def recorded_passes(plan, drafter, count: int, first=None) -> List[Site]:
    """The block calls of the ``count`` draft passes of a step as the RECORDED sequence of those passes holds them
    (``loop.RecordedDraft``): :func:`passes`, with the body of pass 0 as the plan at the rows of a verify step declares
    it (``first``: the passes of a step behind a verify step; ``None``: those of the first step behind a prompt, whose
    every call runs at the rows of ``plan``).  A recorded sequence holds the launches of ONE row count per call, where
    :func:`passes` keeps the facts of both for a traced call: what the sequence holds is counted against these sites
    (:func:`recorded_launches`)."""
    sites = passes(plan, drafter, count)
    if first is None or first is plan or not count:
        return sites
    wide = [replace(site, layer=0) for site in expected(first, drafter)[: drafter.body_calls()]]
    return [*wide, *sites[len(wide) :]]


def form_text(form: Sequence[Tuple[str, object]]) -> str:
    """A form as the table prints it: `` [PDL False, PDL_RELEASE False]``, or nothing for an empty form."""
    return " [" + ", ".join(f"{name} {value}" for name, value in form) + "]" if form else ""


def shape_text(shape) -> str:
    grid, block, shared = shape
    return f"grid {tuple(grid)}, block {tuple(block)}, shared memory {shared:,} B"


def _named(name: str, width: int = 72) -> str:
    """A kernel name as a line names it where the name itself is the statement: whole up to ``width`` characters, else its
    start with its length and a digest of the whole name -- two long names that differ late are told apart by the digest
    (a mangled CUTLASS name runs to more than a thousand characters and carries its operand types far from its start)."""
    if len(name) <= width:
        return name
    return f"{name[: width - 3]}... ({len(name):,} characters, sha256 {hashlib.sha256(name.encode()).hexdigest()[:12]})"


def _short(name: str, width: int = 96) -> str:
    return repr(name if len(name) <= width else name[: width - 3] + "...")


def check_forms(sites: Sequence[Site], call_log: Sequence[Sequence[Call]] = ()) -> List[str]:
    """Item 0, on the objects: for every block whose entry states its launch, the provider row names a form and each field
    it names equals the entry's own form; and every logged call of a block was served by an entry instance that states the
    row's form (``Call.form``: what the adapter read from the object it called).  Returns the sentences of what does not
    hold."""
    failures = []
    # one site per row and call site; a site whose calls have two row counts is held at each (a sentence is said once)
    kinds = {(site.block, site.site): site for site in sites}
    kinds.update({(site.block, site.site, site.wrong, tuple(rows for rows, _ in site.at_rows)): site for site in sites if site.at_rows or site.wrong})
    for site in kinds.values():
        if site.wrong:
            failures.append(f"{site.row}: {site.entry} states no launch for this run ({site.wrong}): the provider table is wrong")
        if not site.form and any(kernel.shape == "entry" for kernel in site.kernels):
            failures.append(f"{site.row}: the row names no form; {site.entry} would be called on its own pick")
        for facts in (site.facts, *(facts for _, facts in site.at_rows)):
            if facts is None:
                continue
            for name, value in site.form:
                if name not in facts.form:
                    failures.append(f"{site.row}: the row's form names {name}, which the form of {site.entry} does not have")
                elif facts.form[name] != value:
                    failures.append(f"{site.row}: the row's form says {name} {value!r}, {site.entry} states {name} {facts.form[name]!r} for this run")
    failures = list(dict.fromkeys(failures))
    by_site = {}  # (block, layer) -> its first call of a step: where a step's calls are not the wiring's, a call is found by name
    for site in sites:
        by_site.setdefault((site.block, site.layer), site)
    served = {}  # (block, call site, the form the serving instance states) -> the first call: one sentence per kind of difference
    for calls in call_log:
        for index, call in enumerate(calls):
            # a block may be called twice in a layer, each call at a site of its own: a call is held against the site at its
            # own place of the wiring
            at = sites[index] if index < len(sites) and (sites[index].block, sites[index].layer) == (call.block, call.layer) else None
            site = at or by_site.get((call.block, call.layer))
            if site is not None and tuple(call.form) != tuple(site.form):
                served.setdefault((call.block, site.site, tuple(call.form)), (site, call))
    for site, call in served.values():
        where = f"{site.name}, the call at {site.site}" if site.site else site.name
        failures.append(
            f"{where}: the adapter served the call with the form{form_text(call.form) or ' []'} ({call.instance or 'no entry instance'}); "
            f"the row says{form_text(site.form) or ' []'}"
        )
    return failures


class Row(NamedTuple):
    """One row of a per-kernel table: block calls of a step, found by their place in the wiring, whose launch records are
    one row.  An exact kernel is a row of its block.  The records between two exact kernels belong to the blocks the
    wiring has there on fallback or host entries: those blocks are one row together, because nothing in the records
    tells one block's launches from the next one's.  The host read that ends a step is a row of its own."""

    blocks: Tuple[str, ...]  # the block of an exact row; the blocks of a gap in wiring order, each once; none for the host read
    relation: str  # "exact" | "fallback" (a host block may share the gap) | "host" | "read"
    sites: Tuple[int, ...]  # the indices, among the sites of a step, of the block calls the row holds


def _table(sites: Sequence[Site], anchors: Sequence[Tuple[int, Kernel]]) -> Tuple[List[Row], List[int], List[Optional[int]]]:
    """``(rows, the row of every exact launch, the row of every gap)`` for the sites of a step and its exact launches
    (``anchors``: site index and census entry, in wiring order).  A gap that declares no family has no row (``None``):
    nothing may be launched there.  The rows stand in the wiring order of their first block call -- the exact rows,
    then the rows of the gaps -- and the host read's row is the last."""
    keys: Dict[tuple, int] = {}
    found: List[list] = []

    def row(blocks: tuple, relation: str, members: Sequence[int]) -> int:
        at = keys.setdefault((blocks, relation), len(found))
        if at == len(found):
            found.append([blocks, relation, []])
        found[at][2] += [index for index in members if index not in found[at][2]]
        return at

    of_anchor = [row((sites[index].block,), "exact", [index]) for index, _ in anchors]
    of_gap: List[Optional[int]] = []
    for gap in range(len(anchors) + 1):
        low = anchors[gap - 1][0] if gap else -1
        high = anchors[gap][0] if gap < len(anchors) else len(sites)
        between = range(max(low, 0), min(high + 1, len(sites))) if low != high else ()
        members = [index for index in between if any(kernel.relation != "exact" for kernel in sites[index].kernels)]
        fallback = any(kernel.relation == "fallback" for index in members for kernel in sites[index].kernels)
        blocks = tuple(dict.fromkeys(sites[index].block for index in members))
        of_gap.append(row(blocks, "fallback" if fallback else "host", members) if members else None)
    row((), "read", [])
    return [Row(blocks, relation, tuple(members)) for blocks, relation, members in found], of_anchor, of_gap


@dataclass
class Comparison:
    """What :func:`compare` found."""

    failures: List[Tuple[int, str]] = field(default_factory=list)  # (step, sentence)
    unobserved: str = ""  # why a launch shape could not be compared, when the records carry none
    steps: int = 0
    launches: List[int] = field(default_factory=list)  # kernels per step
    copies: List[int] = field(default_factory=list)  # copies per step, the host read included
    exact: int = 0  # exact launches per step, as planned
    families: Dict[str, List[int]] = field(default_factory=dict)  # family -> attributed launches per step
    picks: Dict[str, Counter] = field(default_factory=dict)  # family -> kernel name -> the most launches in one step
    served: Dict[str, Counter] = field(default_factory=dict)  # exact row whose entry states no launch -> kernel name -> launches over the pass
    table: List[Row] = field(default_factory=list)  # the rows of a per-kernel table of the pass
    #: per step, per record of the step in its order: the index of the record's row in ``table``; -1 for a record the
    #: check did not attribute (it failed there)
    attributed: List[List[int]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def sentences(self, limit: int = 8) -> List[str]:
        """The failures, one line per distinct sentence with the steps it holds for, at most ``limit`` of them."""
        steps: Dict[str, List[int]] = {}
        for step, sentence in self.failures:
            at = steps.setdefault(sentence, [])
            if step not in at:  # a block that is called twice in a layer can fail twice in one step with one sentence
                at.append(step)
        lines = []
        for sentence, at in list(steps.items())[:limit]:
            more = f" (and {len(at) - 1} more of the {self.steps} traced steps)" if len(at) > 1 else ""
            lines.append(f"step {at[0]}{more}: {sentence}")
        if len(steps) > limit:
            lines.append(f"... and {len(steps) - limit} more kinds of difference")
        return lines


def _span(counts: Sequence[int]) -> str:
    return "0" if not counts else (f"{min(counts):,}" if min(counts) == max(counts) else f"{min(counts):,} to {max(counts):,}")


def compare(steps: Sequence[Sequence[Launch]], sites: Sequence[Site], call_log: Sequence[Sequence[Call]] = ()) -> Comparison:
    """Items 1 to 6 of the kernel check: the launch records of every traced step (each list ends with the step's host read,
    as :func:`split_steps` cuts them) against the sites of one step in wiring order (:func:`expected`); and, where a call log
    is given, the block calls each step made against the wiring."""
    anchors = [(index, kernel) for index, site in enumerate(sites) for kernel in site.kernels if kernel.relation == "exact" for _ in range(kernel.launches)]
    planned = [kernel.id for _, kernel in anchors]
    anchor_ids = set(planned)
    gaps = []  # per gap between two exact launches (before the first, after the last): the families declared there, and its text
    for gap in range(len(anchors) + 1):
        low = anchors[gap - 1][0] if gap else -1
        high = anchors[gap][0] if gap < len(anchors) else len(sites)
        if low == high:  # two launches of one exact row: nothing may sit between them
            gaps.append((set(), f"inside the launches of {sites[low].name}"))
            continue
        declared = {kernel.id for site in sites[max(low, 0) : min(high + 1, len(sites))] for kernel in site.kernels if kernel.relation != "exact"}
        if low < 0:
            where = f"before {sites[high].name}" if high < len(sites) else "in a step whose plan has no exact kernel"
        elif high >= len(sites):
            where = f"after {sites[low].name}"
        else:
            where = f"between {sites[low].name} and {sites[high].name}"
        gaps.append((declared, where))
    wiring = [(site.block, site.layer) for site in sites]
    table, of_anchor, of_gap = _table(sites, anchors)
    cc = plan_class(sites)  # the GPU class the plan states: what a kernel's name is read on
    result = Comparison(steps=len(steps), exact=len(anchors), table=table)
    fail = result.failures.append
    for index, step in enumerate(steps):
        calls = [(call.block, call.layer) for call in call_log[index]] if index < len(call_log) else wiring
        if calls != wiring:
            first = next((n for n, (a, b) in enumerate(zip(calls, wiring)) if a != b), min(len(calls), len(wiring)))
            had = Site(*calls[first], ()).name if first < len(calls) else "nothing"
            want = sites[first].name if first < len(sites) else "nothing"
            fail((index, f"the step made {len(calls)} block calls, the wiring has {len(wiring)}; call {first + 1} is {had}, the wiring has {want} there"))
        body = step[:-1] if step and step[-1].name.startswith(HOST_READ) else list(step)
        rows = [-1] * len(body) + [len(table) - 1] * (len(step) - len(body))  # the row of every record; the host read's is the last
        result.attributed.append(rows)
        ids = [canonical(record, cc) for record in body]
        result.launches.append(sum(kernel_id != COPY for kernel_id in ids))
        result.copies.append(len(step) - result.launches[-1])
        at = [position for position, kernel_id in enumerate(ids) if kernel_id in anchor_ids]
        found = [ids[position] for position in at]
        if found != planned:
            for sentence in _sequence_sentences(planned, found, anchors, sites, [body[position] for position in at]):
                fail((index, sentence))
            continue
        bounds = [-1, *at, len(body)]
        seen: Counter = Counter()
        names: Dict[str, Counter] = {}
        for gap, (declared, where) in enumerate(gaps):
            for position in range(bounds[gap] + 1, bounds[gap + 1]):
                record, kernel_id = body[position], ids[position]
                if kernel_id == COPY:
                    if not declared:
                        fail(
                            (
                                index,
                                f"an undeclared copy {_short(record.name)} {where}: declared are the one host read of a step and the copies of a fallback row",
                            )
                        )
                    else:
                        rows[position] = of_gap[gap]
                    continue
                family = kernel_id if kernel_id in declared else FAMILY_OF.get(kernel_id, "")
                if family and family in declared:
                    rows[position] = of_gap[gap]
                    seen[family] += 1
                    names.setdefault(family, Counter())[record.name] += 1
                elif not kernel_id:
                    fail((index, f"launched {_short(record.name)} {where}; no block of the plan launches it"))
                elif kernel_id in FAMILY_IDS or family:
                    none = "; nothing may sit between two exact rows" if not declared else ""
                    fail(
                        (
                            index,
                            f"launched {_short(record.name)} {where}: a kernel of the fallback family {family or kernel_id}, which no row there declares{none}",
                        )
                    )
                else:
                    fail((index, f"launched {_short(record.name)} {where}: the kernel {kernel_id}, which no block of the plan declares"))
        for family in {family for declared, _ in gaps for family in declared}:
            result.families.setdefault(family, []).append(seen[family])
        for family, counts in names.items():
            picks = result.picks.setdefault(family, Counter())
            for name, count in counts.items():
                picks[name] = max(picks[name], count)
        for position, (site_index, kernel), row in zip(at, anchors, of_anchor):
            record, site = body[position], sites[site_index]
            rows[position] = row
            if kernel.shape != "entry" or site.facts is None:
                result.served.setdefault(site.row, Counter())[record.name] += 1  # no entry states its symbol: the name is what the row shows
                continue
            # a site whose calls have two row counts: the facts of the rows this step's call logged (its calls are the wiring's)
            logged = call_log[index][site_index].rows if site.at_rows and index < len(call_log) and calls == wiring else None
            facts = site.facts_at(logged)
            if record.name not in facts.symbols:  # two symbols of one kernel differ late in their text: both are printed whole
                stated = ", ".join(_short(symbol, 240) for symbol in facts.symbols) or "no compiled kernel"
                fail((index, f"{site.name} launched {_short(record.name, 240)}; {site.entry} names {stated} for this run"))
            elif None in record.shape:
                result.unobserved = "the profiler's kernel records carry no launch arguments (grid, block, shared memory)"
            elif record.shape != tuple(facts.shape):
                fail((index, f"{site.name} launched {kernel.id} with {shape_text(record.shape)}; {site.entry} states {shape_text(facts.shape)}"))
    return result


def _sequence_sentences(planned, found, anchors, sites, records) -> List[str]:
    """Why the exact launches of a step are not the planned ones: a count that differs (items 1 and 2: a missing or an extra
    launch, each named), or the same launches in another order (item 3)."""
    if Counter(planned) == Counter(found):
        first = next(n for n, (a, b) in enumerate(zip(planned, found)) if a != b)
        swapped = first + 1 < len(planned) and planned[first] == found[first + 1] and planned[first + 1] == found[first]
        site = sites[anchors[first][0]]
        other = f"; it is swapped with {sites[anchors[first + 1][0]].name}" if swapped else ""
        return [
            f"the exact launches are not in the wiring order: launch {first + 1} of {len(planned)} is {found[first]} ({_short(records[first].name)}), "
            f"the wiring has {site.name} there{other}"
        ]
    sentences = []
    want, have = Counter(planned), Counter(found)
    calls = Counter(kernel.id for _, kernel in {(index, kernel.id): (index, kernel) for index, kernel in anchors}.values())
    per = {kernel.id: kernel.launches for _, kernel in anchors}

    def count(kernel_id: str) -> str:
        plan = f"{want[kernel_id]} = {calls[kernel_id]} call(s) x {per[kernel_id]} per call" if kernel_id in per else "none"
        return f"the step has {have[kernel_id]} launch(es) of {kernel_id}, the plan {plan}"

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, planned, found, autojunk=False).get_opcodes():
        if tag in ("delete", "replace"):
            for n in range(i1, i2):
                sentences.append(f"{sites[anchors[n][0]].name} did not launch {planned[n]}: {count(planned[n])}")
        if tag in ("insert", "replace"):
            for n in range(j1, j2):
                after = f"after {sites[anchors[i1 - 1][0]].name}" if i1 else "at the start of the step"
                sentences.append(f"launched {found[n]} ({_short(records[n].name)}) {after}, where the plan has no such launch: {count(found[n])}")
    return sentences


def _launched(record: Launch) -> tuple:
    """A launch record as two launch lists are compared on it: a copy as a copy in either spelling, a kernel by its name,
    its grid, its block and its shared memory."""
    if canonical(record) == COPY:
        return (COPY,)
    return (record.name, record.grid, record.block, record.shared_memory)


def _worded(key: tuple, width: int = 72) -> str:
    """Such a record in a sentence: its name, cut at ``width``, and, where the record carries one, its launch shape."""
    if key == (COPY,):
        return "a copy"
    name, *shape = key
    return _short(name, width) + (f" ({shape_text(shape)})" if None not in shape else "")


def _places(body: Sequence[Launch], sites: Sequence[Site], only: Sequence[Tuple[int, RecordingOnly]]) -> Optional[List[Tuple[int, int, RecordingOnly]]]:
    """Where a recording holds what it alone holds, in the launch records of the same step launched from Python (``body``:
    everything in front of its host read): ``(place, index of the site, the launches)`` for every statement, the place
    that of the first exact launch of its site -- the exact launches found as the kernel check finds them
    (:func:`compare`: by their ids, in the wiring order).  ``None`` where the step's exact launches are not the plan's,
    or the site of a statement has none: nothing can then be placed."""
    anchors = [(index, kernel.id) for index, site in enumerate(sites) for kernel in site.kernels if kernel.relation == "exact" for _ in range(kernel.launches)]
    cc = plan_class(sites)
    ids = [canonical(record, cc) for record in body]
    exact = {kernel_id for _, kernel_id in anchors}
    at = [position for position, kernel_id in enumerate(ids) if kernel_id in exact]
    if [ids[position] for position in at] != [kernel_id for _, kernel_id in anchors]:
        return None
    first: Dict[int, int] = {}
    for position, (index, _) in zip(at, anchors):
        first.setdefault(index, position)
    if any(index not in first for index, _ in only):
        return None
    return [(first[index], index, launch) for index, launch in only]


def recorded_step(
    python: Sequence[Sequence[Launch]], replayed: Sequence[Sequence[Launch]], copies: int = 1, updates: int = 3, sites: Sequence[Site] = ()
) -> Tuple[str, str]:
    """A recorded step against the same step launched from Python: ``(PASS | FAIL | NOT OBSERVED, the line's text)``.
    ``python[i]`` and ``replayed[i]`` are the launch records of step ``i`` of a traced pass in the two forms, each ended by
    its host read.  Of a replayed step the records that carry a graph id are the sequence's own; whatever else it
    holds was issued from Python around the replay (the copy of the ids it is fed, the host read) and is not compared.

    Held, step by step: the sequence's records are the kernels and copies of the step launched from Python -- everything
    in front of its host read -- in its order, each with its name, grid, block and shared memory, a copy as a copy in
    either spelling; and behind them stands the recorded step's own tail and nothing else: ``copies`` copies (of the
    chosen ids) and ``updates`` kernels of PyTorch's (the position updates).  The first difference is the sentence.

    What the ``sites`` of the step state that only a recording holds (:func:`recording_only`) is part of the sequence
    that is held: the stated launches, each a kernel of the stated name -- its launch shape is PyTorch's or a library's
    own and not compared --, directly in front of the first exact launch of the site that states them.  A replay
    without them, with one more, or with them at another place differs there, and fails."""
    count = len(replayed)
    head = f"the recorded step: {count} replayed step{'s' if count != 1 else ''}"
    if not count or len(python) < count:
        return (
            NOT_OBSERVED,
            f"{head}: not observed: the pass holds {len(python)} step{'s' if len(python) != 1 else ''} launched from Python to hold them against",
        )
    only = recording_only(sites)
    more = sum(launch.launches for _, launch in only)
    alone = f" and {more} that only a recording holds" if more else ""
    planned = 0
    for index, (step, again) in enumerate(zip(python, replayed)):
        want: list = [_launched(record) for record in step[:-1]]  # everything in front of the host read
        inside = [record for record in again if record.graph[0]]
        if not inside:
            return NOT_OBSERVED, f"{head}: not observed: the profiler's records of a replayed step carry no graph id"
        planned = len(want)
        if only:  # the sequence a recording holds: the step's launches, and in front of a site's first exact launch what the site states
            places = _places(step[:-1], sites, only)
            if places is None:
                named = ", ".join(launch.what for _, launch in only)
                return FAIL, f"{head}: step {index} launched from Python does not launch the plan's exact kernels in the wiring order: {named} cannot be placed"
            for position, site, launch in reversed(places):  # from the last place on: a place in front stays where it is
                want[position:position] = [(launch, sites[site].name)] * launch.launches
        got = [_launched(record) for record in inside]
        blocks, own = got[: len(want)], inside[len(want) :]
        where = f"replayed step {index}"
        at = next((i for i, (a, b) in enumerate(zip(blocks, want)) if not _same(a, b)), min(len(blocks), len(want)))
        if at < len(want):
            stated = isinstance(want[at][0], RecordingOnly)
            wanted = f"{want[at][0].what}, in front of {want[at][1]}" if stated else _worded(want[at])
            if at >= len(blocks):
                return (
                    FAIL,
                    f"{head}: {where} holds {len(got)} launches where the step launched from Python has {planned}{alone}: it ends in front of {wanted}",
                )
            if stated:  # the name at a width that shows what is filled: a fill of another type is another kernel
                return FAIL, f"{head}: {where} launches {_worded(blocks[at], 120)} at launch {at}, where a recording holds {wanted}"
            return FAIL, f"{head}: {where} launches {_worded(blocks[at])} at launch {at}, where the step launched from Python launches {wanted}"
        tail = [canonical(record, plan_class(sites)) for record in own]
        if tail != [COPY] * copies + ["pytorch"] * updates:
            found = ", ".join(_worded(_launched(record)) for record in own) or "nothing"
            behind = f"behind the {planned} launches of the step launched from Python{alone + ',' if alone else ''} {where} holds {found}"
            return FAIL, (
                f"{head}: {behind}, where the recorded step has {copies} cop{'ies' if copies != 1 else 'y'} of the chosen ids and {updates} position updates"
            )
    beside = "".join(
        f", with {launch.launches} launch{'es' if launch.launches != 1 else ''} that only a recording holds -- {launch.what}, in front of {sites[site].name} --"
        for site, launch in only
    )
    return PASS, (
        f"{head} launch the {planned} kernels and copies of the same steps launched from Python, in their order and launch shapes{beside}, and behind them "
        f"{copies} cop{'ies' if copies != 1 else 'y'} of the chosen ids and {updates} position updates"
    )


def _same(found: tuple, wanted: tuple) -> bool:
    """Whether a launch record of a replayed step (:func:`_launched`) is what the recorded step holds at its place: the
    record of the step launched from Python, or -- for launches that only a recording holds, ``(the statement, its
    site)`` -- a kernel of the stated name."""
    if isinstance(wanted[0], RecordingOnly):
        return found != (COPY,) and bool(re.search(wanted[0].kernel, found[0]))
    return found == wanted


# ---------------------------------------------------------------------------------------------------------- a traced pass
@dataclass
class Traced:
    """What a session keeps of one traced pass for the kernel check: the sites of a step, the call log of every traced step
    (one list of calls per step) and the launch records, cut into steps -- or the reason there are none."""

    sites: List[Site]
    call_log: List[List[Call]]
    steps: Optional[List[List[Launch]]] = None
    missing: str = ""  # why nothing was observed
    undeclared: str = ""  # a host read inside a step: the records cannot be cut into the traced steps
    rows: int = 1
    status: str = ""  # set by judge(): PASS | FAIL | NOT OBSERVED
    unobserved: str = ""  # the reason of NOT OBSERVED
    differences: int = 0  # the lines judge() returned
    result: Optional[Comparison] = None
    #: of a session that replays its step: the launch records of the first traced steps run once more as replays, step by
    #: step, and what the recorded step launches behind its blocks, ``(copies, updates)``
    replayed: Optional[List[List[Launch]]] = None
    own_tail: Tuple[int, int] = (1, 3)

    @classmethod
    def of(cls, sites, call_log, records: Sequence[Launch], count: int, missing: str, rows: int, tail: int = 0) -> "Traced":
        """From the launch records of a pass of ``count`` steps (``records`` empty: ``missing`` says why); ``tail``: the steps
        the pass ran behind them as replays of a recorded step, whose records are kept apart (``replayed``)."""
        replayed = [] if tail else None  # of a pass that replayed steps and has no records of them: its line says not observed
        if not records:
            return cls(sites, call_log, missing=missing or "the profiler recorded no kernel activity on this GPU", rows=rows, replayed=replayed)
        steps, _ = split_steps(records)
        if len(steps) != count + tail:  # a block read the device inside a step: an undeclared copy, and no step can be told from the next
            undeclared = f"the records show {len(steps)} host reads for {count + tail} traced steps"
            return cls(sites, call_log, undeclared=undeclared, rows=rows, replayed=replayed)
        return cls(sites, call_log, steps[:count], rows=rows, replayed=steps[count:] if tail else None)

    def recorded_step(self) -> Tuple[str, str]:
        """The line of the recorded step under the kernel check, ``(PASS | FAIL | NOT OBSERVED, its text)``: the replayed
        steps of this pass against the traced steps launched from Python (:func:`recorded_step`).  ``("", "")`` for a
        pass that replayed nothing."""
        if self.replayed is None:
            return "", ""
        if self.steps is None:
            return (
                NOT_OBSERVED,
                f"the recorded step: not observed: {self.unobserved or self.missing or 'the launch records cannot be cut into the traced steps'}",
            )
        return recorded_step(self.steps, self.replayed, *self.own_tail, sites=self.sites)

    def judge(self) -> Tuple[str, List[str]]:
        """Run the kernel check on this pass: ``(PASS | FAIL | NOT OBSERVED, the lines under the check's own line)``.  Where the
        pass has launch records it has one call log per traced step, or it fails: the form check reads from the log which
        entry instance served a call, and the comparison whether a step made the calls of the wiring."""
        failures = check_forms(self.sites, self.call_log)
        lines = [f"form: {sentence}" for sentence in failures]
        if self.undeclared:
            lines.append(f"copies: {self.undeclared}: a block reads the device inside a step, and only the one host read of a step is declared")
        if self.steps is not None and len(self.call_log) != len(self.steps):
            logged, traced = len(self.call_log), len(self.steps)
            has = "no step" if not logged else f"{logged} step{'s' if logged != 1 else ''}"
            lines.append(
                f"calls: the call log holds the block calls of {has} for {traced} traced step{'s' if traced != 1 else ''}: "
                "without one log per traced step nothing shows which entry instance served a call"
            )
        if self.steps is not None:
            self.result = compare(self.steps, self.sites, self.call_log)
            lines += self.result.sentences()
            self.unobserved = self.result.unobserved
        else:
            self.unobserved = self.missing
        self.differences = len(lines)
        self.status = FAIL if lines else (NOT_OBSERVED if self.unobserved else PASS)
        return self.status, lines

    def summary(self) -> str:
        """The check's own line, without its verdict."""
        if self.steps is None:
            return f"not observed: {self.unobserved}" if not self.undeclared else "the launch records cannot be cut into the traced steps"
        r = self.result
        if self.status == FAIL:  # what was attributed is not stated for a pass that does not hold
            kinds = f"{self.differences} kind{'s' if self.differences != 1 else ''} of difference"
            return f"{r.steps} traced steps: {_span(r.launches)} launches per step; {kinds} between the launches and the plan"
        families = ", ".join(f"{family} {_span(counts)}" for family, counts in sorted(r.families.items()) if max(counts, default=0))
        by_family = sum(statistics.median(counts) for counts in r.families.values()) if r.families else 0
        text = (
            f"{r.steps} traced steps: {_span(r.launches)} launches per step; {r.exact} on exact rows, in the wiring order; "
            f"{int(by_family):,} attributed by family to fallback rows and the host path ({families or 'none'}); {_span(r.copies)} copies per step"
        )
        if r.unobserved:
            text += f"; launch shapes not observed: {r.unobserved}"
        return text

    def details(self) -> List[str]:
        """Per exact row what a step launched -- for a row a library serves with the kernel the library launched, by name
        (``Kernel.variants``: printed, never gated; which kernel a call launches is the library's function of facts no
        row names) -- and the kernels a library chose inside the fallback rows (printed, not gated)."""
        lines = []
        calls = Counter((site.block, site.site) for site in self.sites)
        # a call that may have another row count than the plan's (the first pass of a drafter): what the entry states there
        wide = {(site.block, site.site): site.at_rows for site in self.sites if site.at_rows}
        for site in {(site.block, site.site): site for site in self.sites}.values():
            for kernel in site.kernels:
                if kernel.relation != "exact":
                    continue
                made, total = calls[(site.block, site.site)], calls[(site.block, site.site)] * kernel.launches
                count = f"{total} launch{'es' if total != 1 else ''} per step ({made} call{'s' if made != 1 else ''} x {kernel.launches} per call)"
                if site.facts is not None:
                    symbols = ", ".join(site.facts.symbols) or "none compiled"
                    other = "".join(
                        f"; in a call of {rows} rows {shape_text(facts.shape)} and the kernel {', '.join(facts.symbols) or 'none compiled'}"
                        for rows, facts in wide.get((site.block, site.site), ())
                    )
                    lines.append(
                        f"{site.row}: {site.entry}{form_text(site.form)}, {count}; the entry states {shape_text(site.facts.shape)} "
                        f"and the kernel {symbols}{other}"
                    )
                elif kernel.shape == "entry":
                    lines.append(f"{site.row}: {site.entry}{form_text(site.form)}, {count}; the entry states no launch for this run")
                else:  # no entry states its launch: the kernel is held by its name, its count and its place
                    names = self.result.served.get(site.row) if kernel.variants and self.result is not None else None
                    launched = ", ".join(f"{_named(name, 160)} x {times}" for name, times in names.most_common(4)) if names else ""
                    library = f"; the library launched {launched} over the traced steps" if launched else ""
                    lines.append(f"{site.row}: {site.entry}{form_text(site.form)}, {count}; {kernel.id} by name{library}")
        lines += self.served()
        if self.result is not None:
            for family, picks in sorted(self.result.picks.items()):
                if family == "pytorch":
                    continue
                chosen = ", ".join(f"{name if len(name) <= 72 else name[:69] + '...'} x {count}" for name, count in picks.most_common(6))
                more = f", and {len(picks) - 6} more" if len(picks) > 6 else ""
                lines.append(f"chosen by a library inside the fallback rows (printed, not gated): {family}: {chosen}{more}")
        return lines

    def served(self) -> List[str]:
        """For every block whose row names several call sites of an entry: which entry instance served how many calls of the
        first traced step, in which form -- counted from the call log, which the adapters wrote after each call from the
        object they had called.  (Whether each call was served in the form of ITS site is item 0 of the check; this is the
        count.)  A block that is called at named sites and served by no entry there has no instance to count."""
        lines = []
        if not self.call_log:
            return lines
        named = {site.block for site in self.sites if site.site and site.facts is not None}
        counts: Dict[str, Counter] = {}
        for index, call in enumerate(self.call_log[0]):
            # the call's own place of the wiring, where the step made the wiring's calls: a call at a site that no entry
            # serves (another row's site of a block several rows serve) has no instance to count
            at = self.sites[index] if index < len(self.sites) and (self.sites[index].block, self.sites[index].layer) == (call.block, call.layer) else None
            if call.block in named and (at is None or at.facts is not None):
                counts.setdefault(call.block, Counter())[(call.instance, tuple(call.form))] += 1
        for block, by_instance in counts.items():
            parts = "; ".join(f"{count} x {instance or 'no entry instance'}{form_text(form)}" for (instance, form), count in by_instance.items())
            lines.append(f"{block}, as the call log of a traced step has it ({sum(by_instance.values())} calls): {parts}")
        return lines

    def dump(self) -> dict:
        """The census of this pass as plain data: the sites of a step -- each with the row's form (``form``) and, from the call
        log, the entry instance that served it and the form that instance states (``instance``, ``served``) -- and the launch
        records of every traced step, names stored once, each with its start and its end in milliseconds on the
        profiler's clock."""
        names: Dict[str, int] = {}
        steps = []
        cc = plan_class(self.sites)
        for step in self.steps or []:
            facts = [[r.kind, r.grid, r.block, r.shared_memory, r.registers, *r.graph, r.bytes, r.start, r.end] for r in step]
            steps.append([[names.setdefault(r.name, len(names)), canonical(r, cc), *rest] for r, rest in zip(step, facts)])
        logged = {(call.block, call.layer): call for calls in self.call_log for call in calls}
        unlogged = Call("", -1, self.rows, "", ())  # of a pass that made no traced step
        first = self.call_log[0] if self.call_log else []

        def call_at(index: int, site: Site) -> Call:
            """The call of the first traced step at this place of the wiring (a block may be called twice in a layer), else a
            call of that block and layer from any step."""
            if index < len(first) and (first[index].block, first[index].layer) == (site.block, site.layer):
                return first[index]
            return logged.get((site.block, site.layer), unlogged)

        return {
            "rows": self.rows,
            "check": self.status,
            "not_observed": self.unobserved,
            "sites": [
                {
                    "block": site.block,
                    "layer": site.layer,
                    "site": site.site,
                    "entry": site.entry,
                    "instance": call_at(index, site).instance,
                    "form": {name: value for name, value in site.form},
                    "served": {name: value for name, value in call_at(index, site).form},
                    "kernels": [{"id": k.id, "origin": k.origin, "relation": k.relation, "launches": k.launches, "shape": k.shape} for k in site.kernels],
                    "stated": (
                        None
                        if site.facts is None
                        else {"symbols": list(site.facts.symbols), "launch": [list(part) if isinstance(part, tuple) else part for part in site.facts.shape]}
                    ),
                }
                for index, site in enumerate(self.sites)
            ],
            "names": list(names),
            "fields": ["name", "kernel", "kind", "grid", "block", "shared_memory", "registers", "graph_id", "graph_node_id", "bytes", "start_ms", "end_ms"],
            "steps": steps,
        }


# ---------------------------------------------------------------------------------------------------------- the two tables
def _total(calls: str) -> int:
    return sum(int(part) for part in calls.split("/") if part.strip().isdigit())


def table(plan) -> str:
    """The kernel table, first part: planned.  Per block the census entries of its row -- which kernels a call launches and
    how the kernel check will judge them -- decided from the plan alone, before anything is loaded.  A block whose calls
    several rows serve by call site has one line per site, ``<block> at <call site>``, with the row, the entry and the
    whole form of that site."""
    head = ("block", "calls", "provider", "entry [form]", "kernel", "launches", "checked")
    lines = [head]
    exact = rows = chains = 0
    parts = _parts(plan)
    for label, name, site, row, block in parts:
        calls = plan.calls.get(label, "")
        in_plan = getattr(block, "kernels_in", None)  # as the kernel check holds a call (``expected``): with what it launches behind a chain
        kernels = tuple(in_plan(plan)) if callable(in_plan) else tuple(block.kernels)
        launches, checked = "--", "nothing declared"
        if any(kernel.relation == "exact" for kernel in kernels):
            per_call = sum(kernel.launches for kernel in kernels if kernel.relation == "exact")
            launches = str(_total(calls) * per_call) if calls else f"{per_call} per call"
            exact, rows = exact + _total(calls) * per_call, rows + 1
            checked = "name and launch shape, as the entry states them" if any(kernel.shape == "entry" for kernel in kernels) else "name"
            if any(kernel.relation == "engine" for kernel in kernels):  # a row of an entry and of operations with an engine of their own
                checked += "; its operations by name, at least one a call: their own plans, printed"
        elif any(kernel.relation == "host" for kernel in kernels):
            checked = "host path, not compared"
        elif any(kernel.relation == "engine" for kernel in kernels):
            checked = "by name, at least one a call: the operation's own plan, printed"
        elif kernels:
            chains += _total(calls)
            checked = "by family" + (f"; fallback: {row.fallback}" if row.fallback else "")
        # a part of a block several rows serve is one call site: its form is printed whole, and so is the form of a row
        # with a single call site.  A row that serves every call of its block in a form per call site prints the fields
        # they share, and the sites under the table
        at = site or (row.served[0] if len(row.served) == 1 else "")
        forms = f" + one of {len(row.served)} forms, by call site" if row.sites and not at else ""
        form = row.site_form(at) if at else row.form
        cells = (label, calls, block.provider, block.entry + form_text(form) + forms, ", ".join(kernel.id for kernel in kernels) or "--", launches, checked)
        lines.append(cells)
    widths = [max(len(line[i]) for line in lines) for i in range(len(head))]
    sms = f", {plan.facts.sm_count} SMs" if plan.facts.sm_count else ""
    several = plan.tokens_text() if hasattr(plan, "tokens_text") else ""
    run = f"stack {plan.stack}, {plan.sequences} sequence{'s' if plan.sequences > 1 else ''}{several}, {plan.facts.class_text}{sms}"
    text = [f"kernels, planned (decided before the load from {plan.source}; {run})"]
    text += ["  " + "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip() for line in lines]
    for _, name, site, row, _ in parts:  # a row whose entry is called in several forms: the form of every call site it serves
        text += [f"  {name} at {at}:{form_text(fields)}" for at, fields in row.sites if fields is not None and not site and len(row.served) > 1]
    text.append(
        f"  per step: {exact} launch{'es' if exact != 1 else ''} on {rows} exact row{'s' if rows != 1 else ''}, checked one by one in the wiring order; "
        f"the launches of {chains} fallback call{'s' if chains != 1 else ''} and of the host path are attributed by family"
    )
    return "\n".join(text)


def stated(plan, rows: Optional[int] = None) -> str:
    """The kernel table, second part: what the entries of the plan state about their launch once they are built -- the form an
    entry resolved for this run's row count, its launch shape and the symbol of the kernel it compiled.  Never a row: an
    entry's own pick is its answer, not a choice of the table."""
    rows = plan.sequences * plan.tokens if rows is None else rows
    text = [f"kernels, as the entries state them (after the load; {rows} row{'s' if rows != 1 else ''}; never a row of the table)"]
    for _, name, at, row, block in _parts(plan):
        if not any(kernel.shape == "entry" for kernel in block.kernels):
            continue
        for site in [at] if at else list(row.served) or [""]:  # an entry that is called in several forms states each one's launch
            where = f"{name} at {site}" if site else name
            try:
                facts = block.launch_facts(rows, site) if site else block.launch_facts(rows)
            except (ValueError, NotImplementedError) as error:
                text.append(f"  {where}  {block.entry}: states no launch for this run ({error})")
                continue
            symbols = ", ".join(facts.symbols) or "no kernel compiled yet"
            text.append(f"  {where}  {block.entry}{form_text(row.site_form(site))}: {shape_text(facts.shape)}")
            text.append(f"    {symbols}")
    if len(text) == 1:
        text.append("  no block of this plan is served by an entry that states its launch")
    return "\n".join(text)
