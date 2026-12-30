# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Adapters to graphs of cuDNN Frontend that this sample builds itself, with the public graph API (``cudnn.pygraph``).

``fe.batch_invariant_matmul_fp8`` is the multiply of an 8-bit activation by an 8-bit weight on the stored codes of both,
``out[t, n] = bf16(sa * sb * sum_k activation[t, k] * weight[n, k])``, as ONE graph of three operations
(``docs/operations/Matmul.md``, "Batch-invariant FP8 and FP4 forward")::

    y = mul(matmul(activation, weight), mul(sa, sb))

``activation`` is ``[rows, K]`` E4M3 codes in row order, ``weight`` the STORED weight ``[N, K]`` handed over as its
transposed view ``[K, N]`` -- the tensor the decode step's adapter multiplies on, read in place: the load keeps no second
layout of it and the call copies nothing --, ``sa`` and ``sb`` the two static scales as one fp32 element each on the
device (the operand's and the weight's: the graph multiplies them in fp32), and ``y`` ``[rows, N]`` bf16 in row order, a
buffer of the call's own.  The two elements exist before the block's first call (``scale_elements``): the session
makes them from the scales of the block's call sites where it loads or resolves the plan, and a call looks them up --
it launches the engine's kernels and nothing else, and waits for nothing.

The graph asks for the numerical note ``BATCH_INVARIANT`` and is planned by ``build()``: the
engine that serves it is the package's own choice under that note, and the adapter reads its name back
(``selected_engine``) and holds it to :data:`ENGINE`.  It names no engine id, passes no knob, sets nothing of the
process and imports no engine, planner or kernel module.  Nothing of the multiply names a weight row: a weight the load
kept in another block's row order (``weights.BandOrderWeight``) is multiplied on as it is kept, and the rows written on
it carry that order to their reader (``weights.BandOrderRows``).

A graph is one row count and one weight shape: ``(device, rows, N, K)``, the device by the name its tensors state
(:func:`_named`: a session on ``cuda`` and the operands of its calls are one device).  A plan of a prompt pass is one
chunk size, so the block of a plan builds the graph of ITS rows -- while the plan is resolved (``first_use``): the full
chunk's before the load, where a decline belongs; another size at its first pass -- and keeps it for the process
(:data:`_GRAPHS`: every session shares it).  ``compile`` launches the built graph once on zero operands.  A call
never builds: one at another row count than its plan's is a ``ValueError`` that names both counts.

The kernel accumulates in fp32 and rounds once, as the reference multiply does in its own precision: the reference
block of the same name is the twin.  Which kernels the engine launches for a shape, and how many, is its plan and no
fact of a row: the census entry is ``engine`` (``census.Kernel``).

:class:`MatmulBf16Graph` is the same engine's plain multiply of bf16 rows by a bf16 weight, ``out[t, n] = bf16(sum_k
activation[t, k] * weight[n, k])``, as a graph of ONE operation::

    y = matmul(activation, weight)

``activation`` is ``[rows, K]`` bf16 in row order, ``weight`` the stored ``[N, K]`` bf16 weight handed over as its
transposed view ``[K, N]``, and ``y`` ``[rows, N]`` bf16, a buffer of the call's own: no scale, no copy, fp32 sums and
one rounding.  It is built, planned, held to :data:`ENGINE` and kept as the graph above is -- one per ``(device, rows,
N, K)`` (:data:`_BF16_GRAPHS`) -- and it is no block of a plan: it serves ONE part of a block, for the adapter that owns
it.  :class:`GdnPromptGraphGatesBlock` is that adapter: the linear-attention layer of a prompt pass on its three
entries (``fe.GdnPromptEntriesBlock``) with the beta / alpha projection on this multiply.
"""

from __future__ import annotations

import inspect
from typing import NamedTuple

from ..census import Kernel
from ..weights import BandOrderRows, BandOrderWeight, ScaledTensor
from . import PYTORCH_CHAIN, BlockBase
from .fe import DSL_FLOOR, GdnPromptEntriesBlock, _ordinal, serves_floor

#: the engine a graph of this module is held to, by the name the graph states for its selected plan
ENGINE = "batch_invariant_gemm"
#: the fields a row names for its call site: the weight's shape there (out features x in features)
SHAPE_FIELDS = ("OUT_FEATURES", "IN_FEATURES")
#: the graphs of the process, one per (device, rows, out features, in features): built once, shared by every session
_GRAPHS: dict = {}
#: the bf16 graphs of the process (:class:`MatmulBf16Graph`), by the same four: built once, shared by every session
_BF16_GRAPHS: dict = {}
#: what was read of the installed package, once a process: an entry found by its signature, a keyword an entry takes
_READ_ONCE: dict = {}


def _read_once(what, read):
    """``read()`` at the first question for ``what`` in this process, and that answer at every later one: the installed
    package does not change under a run."""
    if what not in _READ_ONCE:
        _READ_ONCE[what] = read()
    return _READ_ONCE[what]


def _takes(operation, keyword: str) -> bool:
    """Whether ``operation`` takes ``keyword``: read from its signature once a process."""
    return _read_once((operation, keyword), lambda: keyword in inspect.signature(operation).parameters)


#: the band the values of the bf16 multiply are held in against a reference multiply that rounds once (``tie_out.BANDS``):
#: the band of the 8-bit graph's rows (``configs._graph_row``), by its name
BF16_BAND = "bf16_rounding"


def _named(device) -> str:
    """A device as a cache of this module names it: its type and, on CUDA, its ordinal.  ``cuda`` without one is the
    current CUDA device (``fe._ordinal``), and every tensor made there states the ordinal: what a plan keeps for a
    session on ``cuda`` is found by a call on that session's operands."""
    kind, index = _ordinal(device)
    return kind if index is None else f"{kind}:{index}"


class OtherEngine(NotImplementedError):
    """The graph is planned, and the plan is not :data:`ENGINE`'s: this installation serves the note with another engine,
    which the row has not run on."""


class Built(NamedTuple):
    """A planned graph with the tensors a call binds, its workspace and the engine it states."""

    graph: object
    activation: object
    weight: object
    activation_scale: object
    weight_scale: object
    out: object
    workspace: object
    engine: str


class MatmulFp8GraphBlock(BlockBase):
    """``y = mul(matmul(activation, weight), mul(sa, sb))`` under the numerical note ``BATCH_INVARIANT``, built with
    ``cudnn.pygraph`` for the rows of the block's plan and the weight shape of its call site; one ``execute`` per call."""

    provider = "cuDNN FE"
    compiles = True
    stored_weights = True  # the weight is multiplied on its stored 8-bit codes: a view, no layout of its own
    any_row_order = True  # ... in the row order the load kept them: nothing of the graph names a weight row
    #: the kernels of the engine that serves the graph: which of them a call launches is the engine's plan for the shape
    kernels = (Kernel(ENGINE, "cuDNN FE", "engine"),)
    #: the device types on which the plan makes the first use (a host test names its own to run it on a stand-in)
    first_use_devices = ("cuda",)
    scale_elements = True  # the two static scales of a call are bound as fp32 elements: made before the first call, never in one
    _rows = None  # of the plan this block serves: sequences x tokens per sequence
    _served = None  # the graph of the last call

    def _cudnn(self):
        import cudnn  # before torch in a sample's own imports; here torch is already loaded by the sample

        return cudnn

    def _on(self, device):
        """The context a graph of ``device`` is planned and executed in: ``device`` as the current CUDA device."""
        import torch

        return torch.cuda.device(device)

    def _shape(self, site: str = "") -> tuple:
        """``(out features, in features)`` of the weight at ``site``, as the row names them.  A row that names another
        field, or leaves one of the two out, is a wrong table: this adapter passes nothing else to the graph."""
        form = self.row.site_form(site)
        fields = dict(form)
        unknown = [name for name, _ in form if name not in SHAPE_FIELDS]
        missing = [name for name in SHAPE_FIELDS if name not in fields]
        if unknown or missing:
            what = f"names {', '.join(unknown)}" if unknown else f"does not name {', '.join(missing)}"
            raise ValueError(
                f"provider row {self.row.key}: its form at {site or 'its one call site'} {what}; this adapter builds its graph from "
                f"{', '.join(SHAPE_FIELDS)} and the rows of the pass, and passes nothing else"
            )
        return tuple(int(fields[name]) for name in SHAPE_FIELDS)

    def _sites(self) -> tuple:
        """The call sites the row serves that the model's wiring has: the graphs a plan builds."""
        named = getattr(self.model, "sites", None)
        called = set(named()) if callable(named) else None
        return tuple(site for site in self.row.served if called is None or site in called) if self.row.sites else ("",)

    def _unmet(self) -> bool:
        """Whether the installation lacks what the engine needs on this GPU class, as far as this adapter can tell without
        the graph: the CuTe DSL's target of the part, by cuDNN Frontend's public probe."""
        from cudnn.frost import cutedsl_runtime_available

        return not cutedsl_runtime_available(tuple(self.facts.cc))

    def _declines(self) -> tuple:
        """The graph's typed declines: an engine's ``NotImplementedError`` and the graph's own "not supported"."""
        return (NotImplementedError, self._cudnn().cudnnGraphNotSupportedError)

    def _installed(self) -> None:
        """A ``NotImplementedError`` (a SKIP) where the installation has not what the row needs: a cuDNN Frontend whose
        graph takes the note and the 8-bit data type, and the CuTe DSL its engines build their kernels with."""
        cudnn = self._cudnn()
        note = getattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT", None)
        if not hasattr(cudnn, "pygraph") or note is None or not hasattr(cudnn.data_type, "FP8_E4M3"):
            raise NotImplementedError(
                f"needs nvidia-cudnn-frontend whose graph takes the numerical note BATCH_INVARIANT on 8-bit operands; this is {cudnn.__version__}: "
                "install from the checkout (see README)"
            )
        import importlib.metadata as metadata

        try:
            installed = metadata.version("nvidia-cutlass-dsl")
        except metadata.PackageNotFoundError:
            installed = None
        if installed is None or not serves_floor(installed, DSL_FLOOR):
            floor = ".".join(str(n) for n in DSL_FLOOR)
            raise NotImplementedError(f"{self.entry} needs nvidia-cutlass-dsl >= {floor}; this is {installed or 'not installed'}")

    def check_support(self, sequences: int, tokens: int) -> None:
        for site in self.row.served or ("",):
            self._shape(site)
        if tokens < 2:
            raise NotImplementedError(f"{self.entry} serves a prompt pass of two tokens per sequence or more; a part of one is a decode step")
        self._installed()
        rule = self.options.get("merge_rule", "largest_scale")
        # the graph reads ONE scale element per operand: a weight merged with a scale per row is not its operand.  Which
        # weights a merge rule gives one scale per row is the family's to say, per call site (``scale_per_row``)
        per_row = getattr(self.model, "scale_per_row", None)
        if rule != "largest_scale" and (not callable(per_row) or any(per_row(site, rule) for site in self.row.served or ("",))):
            raise NotImplementedError(
                f"{self.entry} takes one scale per weight; the merge rule {rule!r} keeps one per weight row: load with the merge rule "
                '"largest_scale", or select another declared row of the block with --provider'
            )
        self._rows = sequences * tokens

    def _build(self, device, rows: int, site: str = "") -> Built:
        """The graph of ``rows`` rows at the weight shape of ``site`` on ``device``: declared, planned under the note and
        held to the engine's name -- once per process."""
        import torch

        device = torch.device(device)
        n, k = self._shape(site)
        key = (_named(device), int(rows), n, k)
        if key not in _GRAPHS:
            cudnn = self._cudnn()
            kinds = cudnn.data_type
            with self._on(device):  # a graph is planned for the current device
                graph = cudnn.pygraph(intermediate_data_type=kinds.FLOAT, compute_data_type=kinds.FLOAT)
                activation = graph.tensor(name="activation", dim=[int(rows), k], stride=[k, 1], data_type=kinds.FP8_E4M3)
                weight = graph.tensor(name="weight", dim=[k, n], stride=[1, k], data_type=kinds.FP8_E4M3)  # the stored [n, k] rows, transposed in place
                activation_scale = graph.tensor(name="activation_scale", dim=[1], stride=[1], data_type=kinds.FLOAT)
                weight_scale = graph.tensor(name="weight_scale", dim=[1], stride=[1], data_type=kinds.FLOAT)
                out = graph.mul(a=graph.matmul(A=activation, B=weight), b=graph.mul(a=activation_scale, b=weight_scale))
                out.set_output(True).set_data_type(kinds.BFLOAT16)
                graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
                graph.build()
                engine = getattr(graph.selected_engine, "name", None) or ""
                if engine != ENGINE:
                    raise OtherEngine(
                        f"the graph of {rows} rows x weight {n} x {k} is planned on {engine or 'a plan that states no engine of the package'} "
                        f"under the note BATCH_INVARIANT; the row of {self.row.key} is held to {ENGINE}"
                    )
                workspace = torch.empty(int(graph.get_workspace_size()), dtype=torch.uint8, device=device)
            _GRAPHS[key] = Built(graph, activation, weight, activation_scale, weight_scale, out, workspace, engine)
        return _GRAPHS[key]

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the plan is resolved, on a real CUDA device: build the graph of the plan's rows at every weight shape the
        pass calls (a build takes no operand).  The engine builds its kernel there and gates the installed toolchain,
        so a decline comes before the load: a ``NotImplementedError`` (a SKIP) where the installation does not meet a
        requirement this adapter can name (``_unmet``) or plans the graph on another engine; a ``ValueError`` (an
        ERROR) for any other decline -- the row then names rows or a weight shape the engine does not serve."""
        import torch

        if not self.facts.total_bytes or "device" not in self.options:  # a plan on stated device facts builds nothing
            return
        if torch.device(self.options["device"]).type not in self.first_use_devices:
            return
        rows = sequences * tokens
        for site in self._sites():
            try:
                self._build(self.options["device"], rows, site)
            except OtherEngine:
                raise
            except self._declines() as error:
                if self._unmet():
                    raise NotImplementedError(f"{self.entry} declines this installation at its first use: {error}") from None
                n, k = self._shape(site)
                raise ValueError(
                    f"the provider table is wrong: the row of {self.row.key} names {rows} rows x weight {n} x {k}, and no plan under the note "
                    f"BATCH_INVARIANT serves that graph: {error}"
                ) from None

    def _execute(self, built: Built, activation, weight, activation_scale, weight_scale, out) -> None:
        with self._on(out.device):
            built.graph.execute(
                {
                    built.activation: activation,
                    built.weight: weight,
                    built.activation_scale: activation_scale,
                    built.weight_scale: weight_scale,
                    built.out: out,
                },
                built.workspace,
            )

    def compile(self, sequences: int, tokens: int) -> None:
        import torch

        device, rows = torch.device(self.options.get("device", "cuda")), sequences * tokens
        e4m3 = torch.float8_e4m3fn
        for site in self._sites():
            n, k = self._shape(site)
            try:
                built = self._build(device, rows, site)  # built while the run was planned (``first_use``): found, not rebuilt
                weight = torch.zeros((n, k), dtype=torch.uint8, device=device).view(e4m3)
                activation = torch.zeros((rows, k), dtype=torch.uint8, device=device).view(e4m3)
                out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)
                one = torch.ones(1, dtype=torch.float32, device=device)  # of this launch alone: no element of a call's scale
                self._execute(built, activation, weight.t(), one, one, out)  # the first launch of the planned graph, before the first pass
            except self._declines() as error:  # after the plan nothing skips: the sentence says whose the decline is
                whose = "this installation" if self._unmet() else "the operands this adapter built"
                raise RuntimeError(f"{self.entry} declines {whose} at its first launch: {error}") from error

    def serving(self) -> tuple:
        """``(graph, form)`` of what served the last call: the graph by its rows, and the weight's shape as the graph's own
        weight tensor states it."""
        if self._served is None:
            return "", ()
        k, n = (int(extent) for extent in self._served.weight.dim)
        rows = int(self._served.activation.dim[0])
        return f"cudnn.pygraph matmul, {rows} rows", tuple(zip(SHAPE_FIELDS, (n, k)))

    def __call__(self, qx, weight, site=""):
        import torch

        stored = getattr(weight, "stored", None)
        if not isinstance(stored, ScaledTensor) or isinstance(stored.scale, torch.Tensor):
            has = "one scale per weight row" if isinstance(stored, ScaledTensor) else "no stored 8-bit codes"
            raise ValueError(
                f"{self.entry} multiplies on the stored 8-bit weight with its one scale; the weight of this call has {has}: "
                "the weights of this session were loaded for another plan (plan every session of a run before the first load: Session.plan_table)"
            )
        if not isinstance(qx, ScaledTensor) or isinstance(qx.scale, torch.Tensor):
            has = "one scale per row" if isinstance(qx, ScaledTensor) else type(qx).__name__
            raise ValueError(f"{self.entry} multiplies static 8-bit codes; this block is handed {has}")
        device, rows = qx.codes.device, int(qx.codes.shape[0])
        n, k = self._shape(site)
        if tuple(stored.codes.shape) != (n, k) or tuple(qx.codes.shape) != (rows, k) or not qx.codes.is_contiguous() or not stored.codes.is_contiguous():
            raise ValueError(
                f"{self.entry} at {site or 'its one call site'} multiplies rows of {k} codes by a weight {n} x {k}, both in row order; this call has "
                f"an operand {tuple(qx.codes.shape)} and a weight {tuple(stored.codes.shape)}"
            )
        built = _GRAPHS.get((_named(device), rows, n, k))
        if rows != self._rows or built is None:  # a block no plan checked has no rows, and serves none
            planned = "no pass" if self._rows is None else f"a pass of {self._rows:,} rows"
            raise ValueError(
                f"{self.entry} is one graph per row count, built with the plan of its pass; this block is of the plan of {planned} and is called "
                f"with {rows:,} rows: a pass of another size has a plan, and a graph, of its own (Session.pass_plan)"
            )
        # the elements of the two scales were made before the pass; one that is missing is an error of the hand-over, by name
        scales = self.scale_element(qx.scale, device, site), self.scale_element(stored.scale, device, site)
        self._served = built
        e4m3 = torch.float8_e4m3fn
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)  # this call's own
        try:
            self._execute(built, qx.codes.view(e4m3), stored.codes.view(e4m3).t(), *scales, out)
        except self._declines() as error:
            raise RuntimeError(f"{self.entry} declined the operands of this pass: {error}") from error
        return stored.written(out) if isinstance(stored, BandOrderWeight) else out  # the rows say whose order their columns stand in

    def compared(self, out):
        """The rows with their columns in the checkpoint's order -- the order of the reference's rows, a multiply over the
        bf16 copy: the rows themselves, unless they were written on codes in a provider's band order."""
        return out.row_major() if isinstance(out, BandOrderRows) else out


class BuiltBf16(NamedTuple):
    """A planned bf16 graph with the tensors a call binds, its workspace and the engine it states."""

    graph: object
    activation: object
    weight: object
    out: object
    workspace: object
    engine: str


class MatmulBf16Graph:
    """``y = matmul(activation, weight)`` on bf16 operands under the numerical note ``BATCH_INVARIANT``, built with
    ``cudnn.pygraph`` for one row count and one weight shape; one ``execute`` per call.  The adapter this multiply
    serves a part of owns it, and the multiply holds no reference back to that adapter: planning (``build``,
    ``first_use``) is handed it as ``owner``, for the row and the installation a sentence there names, and a call
    needs nothing of it.  So an adapter and what it keeps -- the rows its recurrence last returned -- are freed
    with the plan that held them, by reference count."""

    entry = "cudnn.pygraph matmul of bf16 operands, numerical note BATCH_INVARIANT"
    #: the rows of the pass the owning adapter's plan was checked for, as that adapter states them (its ``check_support``): a
    #: call is held to them, whatever graphs the process keeps.  None, and this is the multiply of no plan: it serves no call
    rows = None

    def _cudnn(self):
        import cudnn  # before torch in a sample's own imports; here torch is already loaded by the sample

        return cudnn

    def _on(self, device):
        """The context a graph of ``device`` is planned and executed in: ``device`` as the current CUDA device."""
        import torch

        return torch.cuda.device(device)

    def declines(self) -> tuple:
        """The graph's typed declines: an engine's ``NotImplementedError`` and the graph's own "not supported"."""
        return (NotImplementedError, self._cudnn().cudnnGraphNotSupportedError)

    def installed(self) -> None:
        """A ``NotImplementedError`` (a SKIP) where the installed cuDNN Frontend has no graph that takes the note.  The CuTe
        DSL the engine builds its kernel with is the owning adapter's to ask for."""
        cudnn = self._cudnn()
        if not hasattr(cudnn, "pygraph") or getattr(getattr(cudnn, "numerical_note", None), "BATCH_INVARIANT", None) is None:
            raise NotImplementedError(
                f"needs nvidia-cudnn-frontend whose graph takes the numerical note BATCH_INVARIANT on bf16 operands; this is {cudnn.__version__}: "
                "install from the checkout (see README)"
            )

    def build(self, device, rows: int, n: int, k: int, owner) -> BuiltBf16:
        """The graph of ``rows`` rows by a weight ``n`` x ``k`` on ``device``: declared, planned under the note and held
        to the engine's name -- once per process.  ``owner`` is the adapter whose row a plan on another engine names."""
        import torch

        device = torch.device(device)
        key = (_named(device), int(rows), int(n), int(k))
        if key not in _BF16_GRAPHS:
            cudnn = self._cudnn()
            kinds = cudnn.data_type
            with self._on(device):  # a graph is planned for the current device
                graph = cudnn.pygraph(intermediate_data_type=kinds.FLOAT, compute_data_type=kinds.FLOAT)
                activation = graph.tensor(name="activation", dim=[int(rows), k], stride=[k, 1], data_type=kinds.BFLOAT16)
                weight = graph.tensor(name="weight", dim=[k, n], stride=[1, k], data_type=kinds.BFLOAT16)  # the stored [n, k] rows, transposed in place
                out = graph.matmul(A=activation, B=weight)
                out.set_output(True).set_data_type(kinds.BFLOAT16)
                graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
                graph.build()
                engine = getattr(graph.selected_engine, "name", None) or ""
                if engine != ENGINE:
                    raise OtherEngine(
                        f"the bf16 graph of {rows} rows x weight {n} x {k} is planned on {engine or 'a plan that states no engine of the package'} "
                        f"under the note BATCH_INVARIANT; the row of {owner.row.key} is held to {ENGINE}"
                    )
                workspace = torch.empty(int(graph.get_workspace_size()), dtype=torch.uint8, device=device)
            _BF16_GRAPHS[key] = BuiltBf16(graph, activation, weight, out, workspace, engine)
        return _BF16_GRAPHS[key]

    def first_use(self, device, rows: int, n: int, k: int, owner) -> None:
        """While the plan is resolved: build the graph (a build takes no operand).  The engine builds its kernel there
        and gates the installed toolchain: a ``NotImplementedError`` (a SKIP) where the installation does not meet a
        requirement the owning adapter ``owner`` can name (``_unmet``) or plans the graph on another engine; a
        ``ValueError`` (an ERROR) for any other decline -- the row then names rows or widths the engine does not serve."""
        try:
            self.build(device, rows, n, k, owner)
        except OtherEngine:
            raise
        except self.declines() as error:
            if owner._unmet():
                raise NotImplementedError(f"{self.entry} declines this installation at its first use: {error}") from None
            raise ValueError(
                f"the provider table is wrong: the row of {owner.row.key} names {rows} rows x weight {n} x {k} for its bf16 multiply, and no "
                f"plan under the note BATCH_INVARIANT serves that graph: {error}"
            ) from None

    def __call__(self, activation, weight):
        """``activation`` ``[rows, K]`` bf16 by the stored ``weight`` ``[N, K]`` bf16 -> ``[rows, N]`` bf16, a buffer of
        the call's own, in one ``execute`` of the graph a plan built.  Both operands are read where they stand, so
        each is one contiguous block in row order: anything else is a ``ValueError`` that names it -- nothing is
        copied here.  A call is held to the rows of this multiply's own plan (``rows``) and never builds: at another
        row count -- although a graph of that count may exist in the process, built for another plan --, for a
        multiply of no plan, and where no first use built the graph, it is a ``ValueError`` that names both counts."""
        import torch

        device, rows = activation.device, int(activation.shape[0])
        n, k = (int(extent) for extent in weight.shape)
        bf16 = activation.dtype == weight.dtype == torch.bfloat16
        if not bf16 or tuple(activation.shape) != (rows, k) or not activation.is_contiguous() or not weight.is_contiguous():
            raise ValueError(
                f"{self.entry} multiplies contiguous bf16 rows of {k} values by a contiguous bf16 weight {n} x {k}, both in row order; this call has "
                f"an operand {tuple(activation.shape)} {activation.dtype}{'' if activation.is_contiguous() else ', not contiguous'} and a weight "
                f"{tuple(weight.shape)} {weight.dtype}{'' if weight.is_contiguous() else ', not contiguous'}"
            )
        built = _BF16_GRAPHS.get((_named(device), rows, n, k))
        if rows != self.rows or built is None:  # a multiply no plan checked has no rows, and serves none
            planned = "no pass" if self.rows is None else f"a pass of {self.rows:,} rows"
            raise ValueError(
                f"{self.entry} is one graph per row count, built with the plan of its pass; this multiply is of the plan of {planned} and is called "
                f"with {rows:,} rows x weight {n} x {k}: a pass of another size has a plan, and a graph, of its own (Session.pass_plan)"
            )
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)  # this call's own
        with self._on(device):
            built.graph.execute({built.activation: activation, built.weight: weight.t(), built.out: out}, built.workspace)
        return out


class GdnPromptGraphGatesBlock(GdnPromptEntriesBlock):
    """The linear-attention layer of a prompt pass with all four of its parts on cuDNN Frontend, each ONE call a layer for
    every row of the pass: the conv, the recurrence and the gated norm + quantise on their entries, as the block this
    one extends calls them, and the beta / alpha projection on the bf16 multiply of a graph this sample builds
    (:class:`MatmulBf16Graph`).  The recurrence reads its operands where they stand: the queries, keys and values as
    columns of the conv's rows, the alpha and beta logits as columns of the multiply's rows, ``cu_seqlens`` as a tensor
    of the plan.  The history is read and written where the session keeps it, as one slice of the pool.  What orders
    the launches of a call is in ``providers.fe``, "Launch order of a call of that row"."""

    #: the three entries, the engine of the bf16 multiply -- which of its kernels a call launches is its plan for the
    #: shape -- and around them PyTorch's own launches: the copy of the rows in front of the conv, the copy of the
    #: history that is the conv's initial state, and those the conv operation makes itself around its kernels, which
    #: are its own choice for the call (the copy of the history it leaves into the pool among them).  A call
    #: makes no cast of the slot ids, no gather and no scatter of the history, no copy of a logit and no
    #: ``cu_seqlens``; with other slot ids than the session's own, or a conv without ``final_states_out``, the cast, the
    #: gather and the scatter are back (``_conv_rows``), and ``history_by`` of the block reads ``"index"`` where it reads
    #: ``"pool"`` otherwise.  Two of those launches are statements of this block, the others the conv operation's;
    #: the count of record is a traced call's.  No multiply of a library is left in a call
    kernels = (
        Kernel("causal_conv1d", "cuDNN FE", "engine"),
        Kernel("gdn_forward", "cuDNN FE", "engine"),
        Kernel("gated_norm_quant_prefill", "cuDNN FE", "exact", 1),
        Kernel(ENGINE, "cuDNN FE", "engine"),
        *PYTORCH_CHAIN,
    )
    #: a kernel makes the gate values: a checked pass holds them to the chain's in that kernel's band, by its name
    gate_values_band = BF16_BAND
    _multiply = None  # the bf16 multiply of this block, from its first use on
    _starts = None  # ``cu_seqlens`` of the passes this block has been called for, from its first call on

    def _gates(self) -> MatmulBf16Graph:
        if self._multiply is None:
            self._multiply = MatmulBf16Graph()
        return self._multiply

    def _installed(self) -> None:
        super()._installed()
        self._gates().installed()

    def check_support(self, sequences: int, tokens: int) -> None:
        super().check_support(sequences, tokens)
        self._gates().rows = sequences * tokens  # of this plan's pass: its multiply serves a call of that row count and of no other

    def first_use(self, sequences: int, tokens: int) -> None:
        """While the run is planned, on a real CUDA device: the graph of the gate values at the rows of the plan, built
        in front of the block's own first use, which calls it on scratch operands with the three entries."""
        import torch

        if self.facts.total_bytes and "device" in self.options and torch.device(self.options["device"]).type in self.first_use_devices:
            g = self.model.geometry
            self._gates().first_use(self.options["device"], sequences * tokens, 2 * g.la_value_heads, g.hidden, self)
        super().first_use(sequences, tokens)

    def _logits(self, hidden, p, sequences: int, tokens: int):
        """The beta / alpha logits of every row of the pass -> ``[rows, 2 V]`` bf16, the beta logits first: ONE call of
        the bf16 multiply on the normed rows and the stored weight where they stand, whatever precision the reference
        accumulates in.  The kernel sums in fp32 and rounds once; a checked pass holds its values to the chain's,
        token by token, in the band ``gate_values_band`` names (``compared``, ``tie_out``: the line ``gate values``)."""
        self._asked = self._gates().entry
        return self._gates()(hidden, p.ba_weight)

    def _heads(self, columns, heads: int, dim: int):
        """Columns of the conv's rows as an operand of the recurrence -> ``[rows, heads, dim]``, a view: the operation
        reads a column slice of a wider per-token buffer where it stands."""
        return columns.unflatten(1, (heads, dim))

    def _gate_operands(self, ba, heads: int):
        """The logits as the two operands of the recurrence where the multiply wrote them -> ``(g, beta)``, views of
        ``[rows, V]``: the alpha logits are the second half of a row of ``2 V`` bf16 values and the beta logits the
        first, so the token pitch is ``4 V`` bytes and the column offsets ``2 V`` bytes and 0 (192, 96 and 0 at the 48
        value heads the row names).  The operation takes them under its document's general sentence, "Operands may be
        strided views" (``docs/operations/LinearAttention.md``); the 16-byte sentence behind it is about the rank-3
        operands the kernels move through TMA, which these are not.  Nothing writes the multiply's rows behind the
        multiply: they are a buffer of the call's own."""
        return ba[:, heads:], ba[:, :heads]

    def _cu_seqlens(self, sequences: int, tokens: int, device):
        """``cu_seqlens`` as a tensor of the plan: made at the first call for a pass of ``sequences`` x ``tokens`` on
        ``device`` -- the block's first use, while the run is planned -- and handed to every later one, which launches
        nothing for it.  The operation reads it and writes nothing into it."""
        if self._starts is None:
            self._starts = {}
        key = (str(device), sequences, tokens)
        if key not in self._starts:
            self._starts[key] = super()._cu_seqlens(sequences, tokens, device)
        return self._starts[key]

    def _operation(self):
        """The public operation as the block this one extends finds it, found once a process: finding it reads its
        signature."""
        return _read_once("cudnn.linear_attention.gated_delta_net", super()._operation)

    def _causal_conv(self):
        """The public conv as the block this one extends finds it, found once a process: finding it reads its signature."""
        return _read_once("cudnn.ops.causal_conv1d", super()._causal_conv)

    def _conv_rows(self, x, slot_ids, p, slots, sequences: int, tokens: int):
        """The conv of every token of the pass in one call, as the block this one extends makes it, with the history
        read and written where the session keeps it.  The slots of the pass are the range the state made them
        (``slots.slot_range``: host integers, found by the identity of ``slot_ids`` and its count of in-place writes --
        no value of it is read), so the
        histories of the pass are ONE slice of the pool, ``[sequences, channels, taps]`` as the conv reads a history
        once its last two axes are exchanged.  The initial state is a contiguous copy of that slice -- the conv
        declines an initial state that shares memory with where it writes the history it leaves -- and the slice
        itself is ``final_states_out``: the conv writes the history behind the pass into the pool.  In a state of
        several tokens per sequence the slice keeps the pool's own slot pitch, a view the conv's copy writes through.
        The same bytes as the gather and the scatter of the block above leave, in every slot and column, without the
        cast of the slot ids, the gather and the scatter.

        With slot ids other than the tensor the state made, with that tensor once it has been written in place, on a
        pool no state made, with a range of another count than the sequences of the pass, or with an installed conv
        that has no ``final_states_out``: the statements of the block above.  The bytes are the same either way, so
        the call says which it took: ``history_by`` is ``"pool"`` behind this form and ``"index"`` behind those."""
        conv = self._causal_conv()
        span = slots.slot_range(slot_ids)
        if span is None or span[1] - span[0] != sequences or not _takes(conv, "final_states_out"):
            return super()._conv_rows(x, slot_ids, p, slots, sequences, tokens)
        self.history_by = "pool"
        first, stop = span
        rows = x.unflatten(0, (sequences, tokens)).contiguous()
        weight = p.conv_weight if p.conv_weight.is_contiguous() else p.conv_weight.contiguous()
        pool = slots.conv_storage[first:stop].transpose(1, 2)  # [sequences, channels, taps]: the session's own history, where it stands
        out, _ = conv(rows.transpose(1, 2), weight, None, "silu", initial_states=pool.contiguous(), return_final_states=True, final_states_out=pool)
        return out.transpose(1, 2).flatten(0, 1)
