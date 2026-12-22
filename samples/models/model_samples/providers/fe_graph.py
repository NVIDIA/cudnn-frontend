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
buffer of the call's own.  The graph asks for the numerical note ``BATCH_INVARIANT`` and is planned by ``build()``: the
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
"""

from __future__ import annotations

from typing import NamedTuple

from ..census import Kernel
from ..weights import BandOrderRows, BandOrderWeight, ScaledTensor
from . import BlockBase
from .fe import DSL_FLOOR, _ordinal, serves_floor

#: the engine a graph of this module is held to, by the name the graph states for its selected plan
ENGINE = "batch_invariant_gemm"
#: the fields a row names for its call site: the weight's shape there (out features x in features)
SHAPE_FIELDS = ("OUT_FEATURES", "IN_FEATURES")
#: the graphs of the process, one per (device, rows, out features, in features): built once, shared by every session
_GRAPHS: dict = {}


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
    _rows = None  # of the plan this block serves: sequences x tokens per sequence
    _served = None  # the graph of the last call
    _scalars = None  # (value, device) -> the one fp32 element of that scale on the device: built once per value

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

    def _scalar(self, value: float, device):
        """One fp32 element on the device that holds ``value``, kept per value.  A call that meets a scale for the first
        time makes its element with a fill on the device (``torch.full``), a launch on the current stream like the
        call's own: a tensor built from a Python value is filled on the host and copied over, and that copy waits for
        the stream."""
        import torch

        if self._scalars is None:
            self._scalars = {}
        key = (float(value), _named(device))
        if key not in self._scalars:
            self._scalars[key] = torch.full((1,), float(value), dtype=torch.float32, device=device)
        return self._scalars[key]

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
                one = self._scalar(1.0, device)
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
        self._served = built
        e4m3 = torch.float8_e4m3fn
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=device)  # this call's own
        try:
            self._execute(built, qx.codes.view(e4m3), stored.codes.view(e4m3).t(), self._scalar(qx.scale, device), self._scalar(stored.scale, device), out)
        except self._declines() as error:
            raise RuntimeError(f"{self.entry} declined the operands of this pass: {error}") from error
        return stored.written(out) if isinstance(stored, BandOrderWeight) else out  # the rows say whose order their columns stand in

    def compared(self, out):
        """The rows with their columns in the checkpoint's order -- the order of the reference's rows, a multiply over the
        bf16 copy: the rows themselves, unless they were written on codes in a provider's band order."""
        return out.row_major() if isinstance(out, BandOrderRows) else out
