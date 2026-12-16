# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host entry of the FP8 split-K projection for decode rows and, as a grid of token tiles in one launch, for the rows of a prompt
(``kernel/fp8_projection_decode_e4m3.py``): validation with typed declines,
the plan-time compile and the launch.  No DSL import at module level -- the CuTe DSL is imported inside
:meth:`Fp8ProjectionDecode.compile` after the version / architecture / layer gate (python/cudnn/AGENTS.md Rule 7), so a host without it
can still construct the entry and run its declines.  The binding checks (:func:`check_binding`: type, dtype, device, the lazy negative
bit, shape, contiguity and alignment of every operand) run before EVERY launch, compile-cache hits included: a compiled DSL entry accepts
a tensor of another dtype, footprint or device silently, so the host is a launch's only guard.

The op: ``out[t, n] = bf16(scale * sum_k activation[t, k] * weight[n, k])`` -- ``weight`` [OUT_FEATURES, IN_FEATURES] and ``activation``
[rows, IN_FEATURES] hold E4M3 values (``torch.float8_e4m3fn``), ``scale`` is ONE fp32 element (the caller's product of the activation
scale and the weight scale; read on the device, never on the host), ``out`` [rows, OUT_FEATURES] is bf16, caller-owned and required.
fp32 accumulation in a fixed order per output element (the kernel module's docstring): the K axis is cut into ``split_k`` slices, each
slice is one tensor-core chain in ascending K, the slice sums are added in slice order, the sum is scaled and cast once.

TWO SCALE FORMS, fixed at construction (``scale_form``).  ``"per_tensor"`` (the default): ``scale`` is that one fp32 element.
``"per_channel_row"``: ``scale`` is the pair ``(weight_scale, activation_scale)`` -- ``weight_scale`` fp32 ``[OUT_FEATURES]`` or
``[OUT_FEATURES, 1]``, one per weight row; ``activation_scale`` fp32 ``[rows]``, or ``[R, 1]`` with ``R >= rows`` of which the first
``rows`` elements are read (a row quantiser's own scale buffer binds as it is) -- and the kernel forms
``scale[t, n] = fp32(weight_scale[n] * activation_scale[t])`` first, one fp32 multiply, then multiplies the sum by it and casts:
``out[t, n] = bf16(sum * (weight_scale[n] * activation_scale[t]))``, that association.  Both vectors are read on the device.

NUMERICS AND PICKS.  The output bytes are a function of ``(geometry, split_k, scale_form)`` on one runtime.  ``split_k`` is therefore
fixed at construction -- given, or :func:`split_k_for` of the geometry alone -- and never depends on the row count: a caller that wants
another split builds another entry and owns the statement that the two are different byte classes.  The default split is not a served class
at every geometry: where it is not, the entry is built with an explicit ``split_k`` (``split_k=1`` = one K slice per weight tile, no
cluster reduction) and the decline names the splits the geometry is served at.  Everything else is a performance ``Form``
(weight tile, ring stages, tensor-memory columns, token tile, the weight stream ahead of the dependent-launch wait, the release of the
tensor memory): :func:`pick` per row count on THIS part's readings -- a measured form at the classes of ``ONE_WAVE_CLASSES``, the table
row as written (not measured with this entry; its grid may take more than one wave) with the late tensor-memory release at every
other class -- or the caller's ``form`` as a whole; no form changes a byte, and a row's bytes are the same alone and among any
served number of rows.  Every class of the per-channel-row form runs its row as written and releases the tensor memory late; a caller's own ``form``
there says ``HOLD_TMEM=True`` (the early release is declined by name at construction) and, at a split above one, keeps the 64-row
weight tile (``MMA_M=128`` is declined by name there; the split-1 class takes both tiles).

ROWS.  Up to 32 rows (``ONE_TILE_ROWS``) a call is ONE token tile.  A call of 33 .. 8,192 rows (``MAX_ROWS``, the largest row count
the entry is validated at) is ONE launch too: a grid of ``ceil(rows / 32)`` token tiles of 32 rows, each the thread blocks of a 32-row
call, so its bytes are those of the same rows handed over in calls of 32.  That form always runs the 32-row token tile and always
releases the tensor memory late (its grid takes more than one wave), at every class and under a caller's ``form`` as well; it is the
table row of 32 rows as written and is NOT a measured form -- it is here so that a prompt's rows have this entry's bytes in one call,
not as a statement about its speed.  More than ``MAX_ROWS`` rows are declined by name.

Served (declined otherwise, by name): the geometries, splits and scale forms of ``SERVED_CLASSES``, rows 1 .. 8,192, contiguous
operands with 32-byte aligned storage (4-byte for a scale operand), every operand on the entry's device, no operand a view with torch's
lazy negative bit (``Tensor.is_neg()``, e.g. ``.imag`` of a conjugated complex tensor: its values are the negation of the bytes the
kernel addresses), a compute capability 10.x part, a CuTe DSL >= 4.8.0 that provides the ``cutlass.cute.experimental`` layer the kernel
is written on and whose bound compiler has the part's target (on compute capability 10.7 the DSL's CUDA 13.4 compiler or a newer one:
its CUDA 12 flavor has no such target and is declined by name before any compile).
``out`` must not overlap ``weight``, ``activation`` or the per-tensor ``scale`` (not checked).  The two operands of the
per-channel-row form ARE checked before every launch: ``weight_scale`` (its ``OUT_FEATURES`` elements) and ``activation_scale`` (its
first ``rows`` elements, what the kernel reads) may not share a byte with ``out`` -- ``activation_scale`` is typically another
kernel's output carved from a caller's buffer, and the result of an overlap would depend on the order thread blocks run in.

THE ROW COUNT IS A COMPILE KEY UP TO 32 ROWS (a stated deviation from python/cudnn/AGENTS.md Rule 4, bounded and precedented).  A
one-tile rendering is specialised on ``rows`` (its output bounds and token tile are trace-time constants), so there is one rendering
per row count up to 32, each a fraction of a second to compile; ``GdnDecodeFused`` keys on its row count the same way.  Above 32 rows
the row count is NOT a compile key: every such count runs the ONE token-grid rendering, whose row count is a launch argument, so an
entry holds at most 33 renderings and the length of a prompt never compiles anything.  The plan-time site is
:meth:`Fp8ProjectionDecode.compile` -- ``compile(rows)`` for the rendering of one count, ``compile()`` for all 33 -- after which every
launch is a cache hit; a launch whose rendering was not compiled compiles it on first use, which a serving path should never rely on.

Launch knobs: ``pdl`` (default off) puts the programmatic-stream-serialization attribute on every launch; the kernel then waits for its
predecessor right before it reads ``activation``, while the barrier inits, the tensor-memory allocation and the first weight K tiles
run ahead of that wait.  CALLER OBLIGATION under ``pdl``: no kernel that can still be in flight when the launch starts writes
``weight`` or ``scale`` -- in the per-channel-row form ``weight`` or ``weight_scale``; ``activation_scale`` may be a predecessor's
output like ``activation`` (the kernel waits again right before it reads it).  ``weight_scale`` is held to the weight's rule on
purpose: it is a layer constant, and where the kernel reads it is not part of the contract.  ``pdl_release`` (default: follows
``pdl``) releases the successor after the kernel's last weight issue: a
consumer launched behind it WITH the attribute may start while this kernel runs and must issue its own wait before it reads ``out``,
and if it allocates tensor memory above that wait it must fit beside this kernel's columns (at most 96 per SM at the default forms);
a consumer launched without the attribute is unaffected.

Rules 1-5 on the execute path: views only (``view(torch.uint8)``, ``reshape(1)``; ``reshape(-1)`` and a leading slice of the two
scale vectors), no conversion, no copy, no device allocation, no device read; the launch goes onto torch's current stream of the
entry's device.

``out`` CAN BE A BUFFER ANOTHER DIRECT-CALL ENTRY OF THE DEVICE ALLOCATED FOR ITSELF AND RECORDED
(``cudnn.frost.init_order``), whose initialization (a zero-fill, a fill torch adds under deterministic algorithms, a write its stream
still owes a recycled block) is still queued on the stream that allocated it.  This entry allocates nothing, but its launch is ordered
behind every such pending initialization of the bytes it writes, on whatever stream it runs: the launch stream waits for the event
recorded behind the allocation -- no host wait, never a synchronization of a stream or of the device; under a stream capture the call
waits for that ONE event on the host before its captured launch; nothing is read once the device has no pending record.  The operands
the launch only reads stay the caller's to order.
"""

from typing import Any, Dict, Optional, Tuple

from cudnn.frost import init_order  # imports no framework at module level
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state
from cudnn.frost.pdl import cleared
from cudnn.frost.launch_facts import LaunchShape, kernel_symbols, plain_form

from .kernel.fp8_projection_decode_config import (
    NAME,
    ONE_TILE_ROWS,
    OPERAND_ALIGN_BYTES,
    SCALE_ALIGN_BYTES,
    SCALE_PER_CHANNEL_ROW,
    SM100_SM_COUNT,
    SM100_SMEM_OPTIN_BYTES,
    SM100_SMEM_PER_SM_BYTES,
    THREADS_PER_CTA,
    Cfg,
    Form,
    Geometry,
    Numerics,
    check_geometry_form,
    check_numerics,
    check_scale_form,
    grid_for,
    part_readings,
    pick,
    resolve_form,
    token_tile_for,
    validate_cfg,
)

#: the served compute capabilities as closed ranges of ``10 * major + minor``: SM100-class parts
SUPPORTED_CC_RANGES = ((100, 109),)
SUPPORTED_CC_TEXT = "10.x (SM100-class)"
DSL_FLOOR = (4, 8, 0)
DSL_FLOOR_TEXT = ".".join(str(x) for x in DSL_FLOOR)
#: compute capability -> the oldest CUDA compiler of the DSL that has the part's target, where that is above the DSL's oldest flavor.
#: The DSL binds one compiler flavor per process (its cu12 or its cu13 one, by the driver's CUDA major and what is installed) and
#: refuses a Rubin target on a compiler up to CUDA 13.3 -- from inside the trace, as an internal error.  A default install binds the
#: CUDA 12 flavor even under a CUDA 13 driver, so the combination is reachable on a real cc 10.7 part.
DSL_COMPILER_FLOORS = {(10, 7): (13, 4)}
#: Probe these DSL exports before importing the kernel so a missing symbol gives a named decline.
DSL_LAYER = (
    ("cutlass.cute.experimental", ("jit", "kernel", "compile", "allocate", "tma_load", "dot", "partition_and_copy", "OperationTypeEnum")),
    ("cutlass.cute.experimental.utils", ("make_tmem_layout_acc", "make_t2r_rmem_layout", "get_cta_v_map_ab")),
    ("cutlass.utils.blackwell_helpers", ("make_trivial_tiled_mma", "make_smem_layout_a", "make_smem_layout_b", "get_tmem_load_op")),
    (
        "cutlass.cute.arch",
        ("alloc_tmem", "dealloc_tmem", "relinquish_tmem_alloc_permit", "retrieve_tmem_ptr", "fence_view_async_tmem_load", "griddepcontrol_wait")
        + ("griddepcontrol_launch_dependents", "cluster_arrive_relaxed", "cluster_wait", "block_idx_in_cluster"),
    ),
    ("cutlass.cute.nvgpu.tcgen05", ("commit", "make_tmem_copy", "CtaGroup", "Field")),
    ("cutlass.cutlass_dsl", ("dsl_user_op", "T")),
    # the output tile and, in the per-channel-row scale form, its coordinates and the clamp of a padding row's scale index
    ("cutlass.cute", ("local_tile", "make_identity_tensor")),
    ("cutlass", ("min",)),
    # the tree's shim over the DSL names that moved between releases: it binds each from its owning module and falls back to the older
    # home, so the kernel never reads a deprecated alias; a DSL on which the shim itself does not import declines here, by name
    ("cudnn._cutlass_compat", ("LayoutEnum",)),
)


def cc_supported(cc) -> bool:
    """Whether a ``(major, minor)`` compute capability is one this kernel serves; ``None`` (no CUDA device) is not."""
    if cc is None:
        return False
    code = 10 * int(cc[0]) + int(cc[1])
    return any(lo <= code <= hi for lo, hi in SUPPORTED_CC_RANGES)


def dsl_layer_error() -> Optional[str]:
    """The layer probe: every name of :data:`DSL_LAYER` must import.  Imports the DSL (callers run it after the version gate, right
    before the kernel module's own import).  None when the layer is complete, else a message naming the first missing piece."""
    import importlib

    _, version = cutedsl_state()
    found = " ".join(version) if version else "unknown version"
    for module, names in DSL_LAYER:
        try:
            mod = importlib.import_module(module)
        except Exception as e:  # noqa: BLE001 - any failure to reach the layer is the same answer
            return f"{NAME} is written on {module}, which does not import on the installed CuTe DSL ({found}) ({type(e).__name__}: {e})"
        missing = [n for n in names if not hasattr(mod, n)]
        if missing:
            return f"{NAME} is written on {module}; the installed CuTe DSL ({found}) does not export {', '.join(missing)}"
    return None


def dsl_compiler_version() -> Optional[Tuple[int, int]]:
    """``(major, minor)`` of the CUDA compiler the installed CuTe DSL is bound to in this process, or None when the DSL does not report
    one.  Imports the DSL's version module (callers run it after the version gate)."""
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - a DSL that does not report its compiler is not declined on a value we failed to read
        return None


def dsl_compiler_error(device_cc) -> Optional[str]:
    """The compiler half of the target gate (:data:`DSL_COMPILER_FLOORS`): a part whose target the DSL's bound compiler does not have
    is declined here, by name, instead of failing inside the trace.  None when the compiler has the target, when the part has no
    floor of its own, or when the DSL does not report its compiler."""
    floor = DSL_COMPILER_FLOORS.get(None if device_cc is None else tuple(device_cc))
    compiler = dsl_compiler_version() if floor is not None else None
    if compiler is None or compiler >= floor:
        return None
    _, version = cutedsl_state()
    found = " ".join(version) if version else "unknown version"
    return (
        f"{NAME} on compute capability {device_cc[0]}.{device_cc[1]} needs a CuTe DSL that compiles with CUDA {floor[0]}.{floor[1]} or newer "
        f"(its older compilers have no target for this part); the installed DSL ({found}) compiles with CUDA {compiler[0]}.{compiler[1]} -- "
        f"install 'nvidia-cutlass-dsl[cu13]' and run under a CUDA 13 driver (the DSL binds its cu13 compiler only there)"
    )


def dsl_error(device_cc=None) -> Optional[str]:
    """The Rule-7 gate, in the order a caller can act on: the DSL is installed; its version clears the kernel's floor (4.8.0, through the
    one version parser of :mod:`cudnn.frost.buffers`); it has the target of the part, and so does the compiler it is bound to; it
    provides the layer the kernel is written on.  None when the kernel can be imported and compiled."""
    installed, _ = cutedsl_state()
    if not installed:
        return f"{NAME} requires nvidia-cutlass-dsl >= {DSL_FLOOR_TEXT}; the CuTe DSL is not installed"
    msg = cutedsl_requirement_error(NAME, floor=DSL_FLOOR)
    if msg is not None:
        return msg
    msg = cutedsl_arch_requirement_error(None if device_cc is None else tuple(device_cc))
    if msg is not None:
        return f"{NAME}: {msg}"
    msg = dsl_compiler_error(device_cc)
    if msg is not None:
        return msg
    return dsl_layer_error()


def device_readings(device) -> Tuple[int, int, int]:
    """(shared memory per SM, per-CTA opt-in maximum, multiprocessors) of a CUDA device -- the part's own readings, never constants
    carried across an architecture line (the readers of :mod:`cudnn.frost.device`)."""
    from cudnn.frost.device import resolve_device as _resolve_ordinal
    from cudnn.frost.device import shared_memory_per_block_optin

    import torch

    ordinal = _resolve_ordinal(torch.device(device).index)
    props = torch.cuda.get_device_properties(ordinal)
    per_sm = int(props.shared_memory_per_multiprocessor)
    optin = int(shared_memory_per_block_optin(ordinal))
    sm_count = int(props.multi_processor_count)
    if per_sm <= 0 or optin <= 0 or sm_count <= 0:
        raise RuntimeError(f"{NAME}: the driver reported no usable readings for device {ordinal} (per SM {per_sm} B, opt-in {optin} B, {sm_count} SMs)")
    return per_sm, optin, sm_count


def resolve_device(device):
    """``device`` as a concrete ``torch.device``: a CUDA device given without an index is the CURRENT one, so it compares with an operand's
    device (always indexed for a CUDA tensor) by type AND index; any other device is kept as given."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _check_device(tensors, device, anchor) -> None:
    want = resolve_device(device) if device is not None else tensors[anchor].device
    whose = "the entry's" if device is not None else f"{anchor}'s"
    for name, t in tensors.items():
        if t.device != want:
            raise ValueError(f"{NAME}: every operand must live on one device, {whose} ({want}); {name} is on {t.device}")


def check_binding(weight, activation, scale, out, device=None, geometry: Optional[Geometry] = None, scale_form: Optional[str] = None) -> int:
    """The binding checks, run before every launch (compile-cache hits included): ``TypeError`` for a non-tensor or a dtype,
    ``ValueError`` for an inconsistent shape, alignment or device, ``NotImplementedError`` for a row count, a geometry or a memory
    layout this kernel does not serve (no copy is ever made to serve one) -- an operand that is not contiguous, or one whose lazy
    negative bit is set (``Tensor.is_neg()``: the view's values are the negation of the stored bytes, which are what a launch reads
    and writes; every operand in either scale form, ``out`` included; the lazy conjugate bit exists on complex dtypes only, and none
    is served).  Returns ``rows = activation.shape[0]``.  ``device`` (an
    entry's: a concrete CUDA ordinal) requires every operand on exactly that device; without it the operands must share ``weight``'s.
    ``geometry`` defaults to the weight's own shape.  ``scale_form`` (None = ``"per_tensor"``) says what ``scale`` is: one fp32 element,
    or under ``"per_channel_row"`` the pair ``(weight_scale, activation_scale)`` -- ``TypeError`` for anything but a pair, each member
    checked under its own name, and ``ValueError`` when the elements the kernel reads of either share a byte with ``out``.  Host-only
    metadata arithmetic, no device work."""
    import torch

    per_channel_row = check_scale_form(scale_form) == SCALE_PER_CHANNEL_ROW
    if per_channel_row:
        if not isinstance(scale, (tuple, list)) or len(scale) != 2:
            raise TypeError(f"{NAME}: scale must be (weight_scale, activation_scale) under scale_form={SCALE_PER_CHANNEL_ROW!r}, got {type(scale).__name__}")
        scales = dict(weight_scale=scale[0], activation_scale=scale[1])
    else:
        scales = dict(scale=scale)
    tensors = dict(weight=weight, activation=activation, **scales, out=out)
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{NAME}: {name} must be a torch.Tensor, got {type(t).__name__}")
    _check_device(tensors, device, "weight")
    dtypes = dict(weight=torch.float8_e4m3fn, activation=torch.float8_e4m3fn, out=torch.bfloat16, **{name: torch.float32 for name in scales})
    for name, t in tensors.items():
        if t.dtype != dtypes[name]:
            raise TypeError(f"{NAME}: {name} must be {dtypes[name]} (kernel-native; callers convert), got {t.dtype}")
    for name, t in tensors.items():
        if t.is_neg():
            raise NotImplementedError(
                f"{NAME} serves operands without the lazy negative bit (the kernel reads and writes the stored bytes, and the values of such a "
                f"view are their negation; no copy is made); {name} has is_neg() set"
            )
    if geometry is None:
        if weight.dim() != 2:
            raise ValueError(f"{NAME}: weight must be [out features, in features]; got {tuple(weight.shape)}")
        geometry = Geometry(int(weight.shape[0]), int(weight.shape[1]))
    geometry = check_geometry_form(geometry, scale_form)  # the served-geometry declines, by name
    n, k = geometry.OUT_FEATURES, geometry.IN_FEATURES
    if tuple(weight.shape) != (n, k):
        raise ValueError(f"{NAME}: weight must be [{n}, {k}] at {geometry.describe()}; got {tuple(weight.shape)}")
    if activation.dim() != 2 or activation.shape[1] != k:
        raise ValueError(f"{NAME}: activation must be [rows, {k}] at {geometry.describe()}; got {tuple(activation.shape)}")
    rows = int(activation.shape[0])
    token_tile_for(rows)  # ValueError below one row, NotImplementedError past the ceiling
    if tuple(out.shape) != (rows, n):
        raise ValueError(f"{NAME}: out must be exactly [{rows}, {n}] (the rows of the activation); got {tuple(out.shape)}")
    if per_channel_row:
        weight_scale, activation_scale = scale
        if tuple(weight_scale.shape) not in ((n,), (n, 1)):
            raise ValueError(f"{NAME}: weight_scale must be [{n}] or [{n}, 1] (one fp32 per weight row); got {tuple(weight_scale.shape)}")
        shape = tuple(activation_scale.shape)
        if shape != (rows,) and not (len(shape) == 2 and shape[1] == 1 and shape[0] >= rows):
            raise ValueError(
                f"{NAME}: activation_scale must be [{rows}], or [R, 1] with R >= {rows} (one fp32 per activation row; the first {rows} are "
                f"read); got {shape}"
            )
    elif scale.numel() != 1:
        raise ValueError(f"{NAME}: scale must hold one fp32 element (the per-tensor scale product); got {tuple(scale.shape)}")
    for name in ("weight", "activation", "out", *(scales if per_channel_row else ())):
        if not tensors[name].is_contiguous():
            raise NotImplementedError(
                f"{NAME} serves contiguous operands; {name} has shape {tuple(tensors[name].shape)} and strides {tuple(tensors[name].stride())}"
            )
    aligns = dict(weight=OPERAND_ALIGN_BYTES, activation=OPERAND_ALIGN_BYTES, out=OPERAND_ALIGN_BYTES, **{name: SCALE_ALIGN_BYTES for name in scales})
    for name in ("weight", "activation", "out", *scales):
        align = aligns[name]
        if tensors[name].data_ptr() % align:
            raise ValueError(f"{NAME}: {name} must start at a {align}-byte aligned address, got data_ptr % {align} = {tensors[name].data_ptr() % align}")
    if per_channel_row:
        # The two operands this form adds are checked against the bytes the launch writes; each over the elements the kernel reads.
        written = init_order.span(out)
        for name, elements in (("weight_scale", n), ("activation_scale", rows)):
            read = init_order.span(tensors[name], elements)
            if read[0] < written[1] and written[0] < read[1]:
                raise ValueError(f"{NAME}: {name} must not overlap out: the {elements} fp32 elements read of it share bytes with the [{rows}, {n}] out")
    return rows


def check_support(weight, activation, scale, out, device_cc=None, device=None, geometry: Optional[Geometry] = None, scale_form: Optional[str] = None) -> int:
    """Typed declines, before any DSL import: the binding checks of :func:`check_binding` plus the architecture gate
    (``NotImplementedError`` for a part this kernel does not serve).  ``device_cc`` overrides the compute-capability probe (tests)."""
    import torch

    rows = check_binding(weight, activation, scale, out, device=device, geometry=geometry, scale_form=scale_form)
    dev = weight.device
    if device_cc is None and dev.type != "cuda":
        raise NotImplementedError(f"{NAME} serves CUDA tensors only; the operands are on {dev}")
    cc = tuple(torch.cuda.get_device_capability(dev)) if device_cc is None else tuple(device_cc)
    if not cc_supported(cc):
        raise NotImplementedError(f"{NAME} serves compute capability {SUPPORTED_CC_TEXT}; this device is {cc[0]}.{cc[1]}")
    return rows


class Fp8ProjectionDecode:
    """One projection geometry at one split and one scale form, compiled per row count up to 32 rows and once for every larger row
    count, and shared by every layer of that geometry: the tensors are launch arguments, nothing is captured at construction.

    ``geometry``: the weight's ``Geometry(OUT_FEATURES, IN_FEATURES)``.  ``split_k``: the number of K slices, a NUMERICS attribute (None =
    :func:`split_k_for` of the geometry); it is fixed for the entry's life.  ``form``: a ``Form`` that overrides the measured pick as a
    whole for every row count (it has no numerics field); without it the entry takes :func:`pick` per row count on this part's
    readings.  ``pdl`` / ``pdl_release``: the launch knobs of the module docstring (None = off / follows ``pdl``).  ``scale_form``: what
    ``scale`` is at every call, a NUMERICS attribute fixed for the entry's life -- None or ``"per_tensor"`` = one fp32 element,
    ``"per_channel_row"`` = the pair ``(weight_scale, activation_scale)`` of the module docstring.

    The device is resolved to a concrete CUDA ordinal at construction and every operand of every launch must live on exactly it.  An
    entry built for a non-CUDA device (host tests) keeps the SM100-class reference readings; it validates and picks, and declines to
    compile.  Construction resolves and validates the form of EVERY served row count, so a row count the entry admits never declines on
    the execute path: a part that cannot hold a form is a ``NotImplementedError`` (a part fact), a given ``form`` no SM100-class part
    can run a ``ValueError`` (a knob combination) -- either raised here.

    What a row count launches is readable without a launch: :meth:`kernel_symbols_for`, :meth:`form_for` and :meth:`launch_shape_for`
    (the launch facts of :mod:`cudnn.frost.launch_facts`)."""

    def __init__(
        self,
        device,
        geometry: Geometry,
        split_k: Optional[int] = None,
        form: Optional[Form] = None,
        pdl: Optional[bool] = None,
        pdl_release: Optional[bool] = None,
        scale_form: Optional[str] = None,
    ):
        self.device = resolve_device(device)
        self.numerics: Numerics = check_numerics(geometry, split_k, scale_form)
        self.geometry: Geometry = self.numerics.GEOM
        self.split_k: int = self.numerics.SPLIT_K
        self.scale_form: str = self.numerics.SCALE_FORM
        if form is not None and not isinstance(form, Form):
            raise TypeError(f"{NAME}: form must be a fp8_projection_decode_config.Form, got {type(form).__name__}")
        self.form: Optional[Form] = form
        self.pdl = bool(pdl) if pdl is not None else False
        self.pdl_release = bool(pdl_release) if pdl_release is not None else self.pdl
        self.device_cc: Optional[Tuple[int, int]] = None
        readings = (SM100_SMEM_PER_SM_BYTES, SM100_SMEM_OPTIN_BYTES, SM100_SM_COUNT)
        if self.device.type == "cuda":
            import torch

            self.device_cc = tuple(torch.cuda.get_device_capability(self.device))
            if not cc_supported(self.device_cc):
                raise NotImplementedError(f"{NAME} serves compute capability {SUPPORTED_CC_TEXT}; this device is {self.device_cc[0]}.{self.device_cc[1]}")
            readings = device_readings(self.device)
        self.readings: Dict[str, int] = part_readings(*readings)
        #: the one-tile renderings, by row count
        self.cfgs: Dict[int, Cfg] = {rows: self._resolve(rows) for rows in range(1, ONE_TILE_ROWS + 1)}
        #: the token-grid rendering: the one every row count above ``ONE_TILE_ROWS`` runs (resolved at the first such count; the
        #: resolution reads nothing of the count but that it is above one tile)
        self.grid_cfg: Cfg = self._resolve(ONE_TILE_ROWS + 1)
        self.compiled: Dict[Cfg, Any] = {}
        self._kernel_module = None
        #: the device's records of entry-owned allocations whose initialization may be pending (shared by every entry of the device)
        self._pending = init_order.pending_of(self.device)

    def _resolve(self, rows: int) -> Cfg:
        """The validated rendering of one row count: the given form, or the pick on this part's readings."""
        r = self.readings
        if self.form is None:
            form = pick(self.numerics, rows, r["SM_COUNT"], r["SMEM_PER_SM_BYTES"], r["SMEM_OPTIN_BYTES"])
        else:
            form = self.form
        cfg = cleared(resolve_form(self.numerics, rows, form, r, pdl=self.pdl, pdl_release=self.pdl_release))
        try:
            validate_cfg(cfg)
        except ValueError as e:
            reference = part_readings(SM100_SMEM_PER_SM_BYTES, SM100_SMEM_OPTIN_BYTES, SM100_SM_COUNT)
            try:
                validate_cfg(resolve_form(self.numerics, rows, form, reference, pdl=self.pdl, pdl_release=self.pdl_release))
            except ValueError:
                raise ValueError(f"{NAME}: the form cannot be served at {rows} rows on any SM100-class part: {e}") from e
            raise NotImplementedError(f"{NAME} does not serve this part at {rows} rows: {e}") from e
        return cfg

    def cfg_for(self, rows: int) -> Cfg:
        """The rendering a row count runs: its numerics, its performance form (the pick or the given form) and the launch knobs; resolved
        and validated at construction (the typed declines of a row count outside 1 .. ``MAX_ROWS`` are raised on every call).  Every
        row count above ``ONE_TILE_ROWS`` returns the SAME rendering, the token-grid one."""
        token_tile_for(rows)
        return self.cfgs[rows] if rows <= ONE_TILE_ROWS else self.grid_cfg

    def key(self, rows: int) -> tuple:
        """The compile key: plan-time facts only -- the rendering of the row count (geometry, split, form, launch knobs, and the row
        count itself up to ``ONE_TILE_ROWS``; one key for every count above)."""
        return (self.cfg_for(rows),)

    # ---- launch facts (cudnn.frost.launch_facts): three read-only answers per served row count ----
    def kernel_symbols_for(self, rows: int) -> Tuple[str, ...]:
        """The symbol of the kernel this entry has compiled for ``rows``: a one-element tuple, empty until that row count's rendering
        is compiled (every row count above ``ONE_TILE_ROWS`` shares one rendering, hence one symbol, with ``r0`` for its rows).
        At a class of ``SHAPE_SYMBOL_CLASSES`` the symbol names the weight's shape and nothing of the split, the form or the row count
        -- every rendering of one geometry shares it -- so it never proves a form (:meth:`form_for` states it).  At every other class
        the symbol carries the rendering's ``Cfg.SYMBOL_TEXT`` right behind the kernel's name (inside its first 100 characters): two
        renderings that differ in a field the kernel depends on have two symbols, and :meth:`form_for` still states the form."""
        fn = self.compiled.get(self.cfg_for(rows))
        return kernel_symbols(() if fn is None else (fn,), NAME)

    def form_for(self, rows: int) -> Dict[str, Any]:
        """The form of ``rows`` as plain data: every field of the rendering :meth:`cfg_for` returns -- the geometry as a nested
        ``dict``, the split, the row count (``ROWS``; 0 = the token-grid rendering, which is not specialised on a count), the
        performance form resolved for it (weight tile, stages, token tile, tensor-memory columns, the weight stream ahead of the wait,
        the tensor-memory release), the launch knobs, this part's readings and the scale form.  The rendering is the whole compile key,
        so nothing else is part of it."""
        return plain_form(self.cfg_for(rows))

    def launch_shape_for(self, rows: int) -> LaunchShape:
        """``(grid, block, shared memory)`` of the launch of ``rows``: one cluster of ``SPLIT_K`` thread blocks along y per ``MMA_M``
        weight rows along x and per token tile, so grid ``(OUT_FEATURES / MMA_M, SPLIT_K x token tiles, 1)`` -- one token tile up to
        ``ONE_TILE_ROWS`` rows, ``ceil(rows / 32)`` above; 256 threads; ``SMEM_BYTES`` of shared memory per thread block (the two
        operand rings, the barriers and the reduction mailbox: what the launch reserves)."""
        cfg = self.cfg_for(rows)
        return LaunchShape(grid_for(cfg, rows), (THREADS_PER_CTA, 1, 1), cfg.SMEM_BYTES)

    def compile(self, rows: Optional[int] = None) -> None:
        """Plan-time compile: the rendering of one row count, or every rendering when ``rows`` is None (the ``ONE_TILE_ROWS`` one-tile
        renderings and the token-grid rendering, which serves every larger row count).  Typed declines first (the row count, the
        device, the compute capability), then the DSL gate, then one trace-compile per rendering that is not compiled yet, under the
        entry's device.  Needs no operand."""
        if rows is None:
            for r in range(1, ONE_TILE_ROWS + 2):
                self.compile(r)
            return
        cfg = self.cfg_for(rows)
        if self.device.type != "cuda":
            raise NotImplementedError(f"{NAME} serves CUDA devices only; this entry was built for {self.device}")
        if cfg in self.compiled:
            return
        import torch

        msg = dsl_error(self.device_cc)
        if msg is not None:
            raise NotImplementedError(msg)
        from .kernel import fp8_projection_decode_e4m3 as mod

        with torch.cuda.device(self.device):
            self.compiled[cfg] = mod.compile_kernel(cfg)
        self._kernel_module = mod

    def __call__(self, weight, activation, scale, out):
        """Launch on torch's current stream of the entry's device; returns ``out`` (the caller's tensor, every row written).  ``scale``
        is what the entry's scale form says: one fp32 element, or the pair ``(weight_scale, activation_scale)``.  Every launch re-runs
        the binding checks before the compiled kernel is looked up.  Compiles on first use of a rendering that :meth:`compile` has not
        seen."""
        import cuda.bindings.driver as cuda
        import torch

        rows = check_binding(weight, activation, scale, out, device=self.device, geometry=self.geometry, scale_form=self.scale_form)
        cfg = self.cfgs[rows] if rows <= ONE_TILE_ROWS else self.grid_cfg
        if cfg not in self.compiled:
            self.compile(rows)
        # A compiled launchable belongs to its device's context: launch under the one it was compiled in.  The DLPack views of the
        # operands are built under the same guard -- their export negotiates with the current device, which need not be the entry's.
        with torch.cuda.device(self.device):
            # The three scale slots of the compiled entry: the form's own operands as views, None where the form has no such operand.
            if self.scale_form == SCALE_PER_CHANNEL_ROW:
                scales = (None, scale[0].reshape(-1), scale[1].reshape(-1)[:rows])
            else:
                scales = (scale.reshape(1), None, None)
            # The token-grid rendering declares the row extents of ``out`` and of ``activation_scale`` symbolic: its own views.
            views = self._kernel_module.token_grid_launch_args if cfg.TOKEN_GRID else self._kernel_module.launch_args
            args = views(weight.view(torch.uint8), activation.view(torch.uint8), out, *scales)
            stream = torch.cuda.current_stream(self.device)
            if self._pending:  # empty in the steady state: a warm call does nothing here
                init_order.order_behind(self._pending, stream, (init_order.span(out),))
            self.compiled[cfg](*args, cuda.CUstream(stream.cuda_stream))
        return out
