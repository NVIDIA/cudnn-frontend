# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host entry of the norm pair + quantize DECODE kernel (``kernel/norm_pair_quant_decode_f16.py``): validation with typed
declines, the plan-time compile and the one launch.  No DSL and no torch import at module level -- the CuTe DSL is imported inside
:meth:`NormPairQuantDecode.compile` after the version / target / compiler gates (python/cudnn/AGENTS.md Rule 7), so a host
without it can still construct the entry and run its declines.  The binding checks (:func:`check_binding`: type, device, dtype,
the lazy negative bit, shape, strides, alignment and overlap of every operand) run before EVERY launch, compile-cache hits
included -- the compile key is the config alone and the kernel takes its operands as addresses, so the host is a launch's only
guard.  The overlap check covers the outputs the call does NOT pass too: the entry's own buffers of the row count are operands of
the launch like the passed ones.

The op, per row of two ``[rows, hidden]`` bf16 slabs ``a`` and ``b`` (fp32 arithmetic on the bf16 values)::

    y_a     = bf16( a * rsqrt(mean(a^2) + eps) * (1 + weight_a) )     the RMSNorm of each half, under its own weight
    y_b     = bf16( b * rsqrt(mean(b^2) + eps) * (1 + weight_b) )
    amax    = max |y_j|                                               over BOTH halves of the row
    scale   = max( amax / 448, fp32(1 / (448 * 512)) )                one correctly rounded fp32 division; the floor is 0x36924925
    inv     = 1 / scale                                               one correctly rounded fp32 division
    code_j  = e4m3( clamp(y_j * inv, -448, 448) )                     a's half in columns 0 .. hidden - 1, b's behind it

A decode-step entry: two RMSNorms and the dynamic FP8 quantization of their outputs side by side -- ONE scale per row over both
halves, the operand an FP8 multiply reads next -- in one launch.  The consumer reads ``code * scale``.  It is not two launches of
a per-row form: each of those would form its own row scale.  The bytes are those of the composition it replaces: per half the
normalized bf16 values of ``AddNormQuantDecode`` in its form ``add=False, bf16=True, quant=None``, then the per-row rule of
``RowQuantizeFp8Decode`` on the two halves side by side.

Served (declined otherwise, by name): ``hidden`` 5120 (2 x 5120 codes per row); ``eps`` a finite positive float; ``rows``
1 .. 1024 (a RUNTIME kernel argument); ``a`` and ``b`` bf16 ``[rows, hidden]`` of one row count, each contiguous along its last
axis, its row stride a multiple of 8 elements (whole 16-byte vectors: the rows of a wider slab bind as they are), and they may be
the same tensor; ``weight_a`` and ``weight_b`` bf16 ``[hidden]`` or ``[1, hidden]``, contiguous; ``codes`` E4M3
``[>= rows, 2 x hidden]`` and ``scales`` fp32 ``[>= rows, 1]``, both contiguous; ``a``, ``b`` and the weights 16-byte aligned
(their 128-bit loads), ``codes`` 8-byte (its 64-bit stores), ``scales`` 4-byte; every operand on the entry's device; no written
operand overlapping another operand; no operand a view with torch's lazy negative bit (``Tensor.is_neg()``, e.g. ``.imag`` of a
conjugated complex tensor: its values are the negation of the bytes the kernel addresses); a compute capability 10.x part; a
CuTe DSL >= 4.8.0 that holds the part's target and compiles it (cc 10.7: the CUDA 13 toolchain flavour).  A row whose normalized
values hold a NaN or an infinity leaves THAT ROW's codes and scale unspecified; every other row is unaffected.  Nothing is
checked on the host (Rule 3).

Launch knobs, default off, neither changes a byte.  ``pdl=True``: the launch carries the programmatic-stream-serialization
attribute and the kernel waits for its stream predecessor behind its loads of the two weights and BEFORE every read of ``a`` /
``b`` and every store.  ``pdl_release`` (``None`` follows ``pdl``; ``True`` needs ``pdl=True``): the kernel releases its
dependents as its FIRST statement, in front of its own wait.  That differs from ``AddNormQuantDecode``, whose default releases
directly behind its own wait: the launch arm of this entry is ``release_wait`` where that entry's is ``wait_release``.  CALLER
OBLIGATIONS: (1) ``weight_a`` and ``weight_b`` are not written by any launch that may still be running when this one starts
(constants of the layer: the kernel reads them in front of its wait); (2) every launch that can start before this one completes
waits for it before reading ``codes`` / ``scales`` and before writing any operand of this call; (3) under ``pdl_release`` such
a dependent can run beside this kernel AND beside this kernel's predecessor, so what it does in front of its own wait is reads
of layer constants only.  The launch runs on ``torch.cuda.current_stream`` of the entry's device, under that device, and the
caller's current device is restored behind it (Rule 5).

Output ownership is PER OUTPUT.  An output the caller passes is the caller's and is returned as given (rows past the call's are
untouched).  An output the caller does not pass is the entry's: one pair per row count, allocated by ``compile(rows)`` /
``outputs(rows)`` or at the first call of that row count -- call ``compile(rows)`` for every row count before a stream capture.
The pairs are never freed (a pair of ``r`` rows holds ``r x (2 x hidden + 4)`` bytes): a caller that sweeps many row counts
passes its own outputs.  THE ALLOCATION OF AN ENTRY-OWNED PAIR IS STREAM WORK of torch's current stream of the entry's device at
that moment: the pair is not initialized by the entry, but under deterministic algorithms torch fills it, and its blocks can be
recycled ones that stream still owes a write.  EVERY launch that writes bytes of the pair is ordered behind that work on WHATEVER
stream it runs, HOWEVER the tensor reached the call -- the entry's own output of the row count, or a tensor taken with
``outputs`` and passed back, whole or as a view, at this row count or another, by this entry or by another entry that orders its
launches the same way (``cudnn.frost.init_order``; the test is one of addresses).  The launch stream waits for the event recorded
behind the allocation -- a stream-side wait: no host wait, never a synchronization of a stream or of the device -- so
``compile(rows)`` may run on any stream.  A captured launch cannot carry that dependency: a call that finds the work still
pending under a capture waits for that ONE event on the host before its captured launch (set-up, never part of a replay; a pair
allocated before the capture needs no wait once its stream's earlier work is done).  NOT ordered: a pair allocated INSIDE a stream
capture (nothing is recorded: allocate before the capture).  WHAT STAYS THE CALLER'S: ``a``, ``b`` and the weights, which a
launch only reads, and the caller's own reads and writes of a returned tensor outside a call of an entry.  Entry-owned outputs
are valid until the entry's next call at that row count from ANY host thread (stream order does not serialize host calls: two
host threads that share one entry pass their own outputs or build one entry each).  A returned entry-owned output cannot come
back as ANOTHER operand of a call that writes it by default: such a call is declined (``ValueError``) before the launch.
Workspace: none.  The warm path allocates nothing and reads no device memory to the host; the one host wait of the entry is the
one above.
"""

from typing import Any, Dict, Optional, Tuple

from cudnn._torch_stream import device_context  # imports no framework at module level
from cudnn.frost import init_order  # imports no framework at module level
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state
from cudnn.frost.pdl import cleared
from cudnn.frost.launch_facts import LaunchShape, kernel_symbols, plain_form

from .kernel.norm_pair_quant_decode_config import (
    ELEMENT_BYTES,
    MAX_ROWS,
    NAME,
    SERVED_HIDDEN,
    VEC,
    Cfg,
    validate_cfg,
    validate_eps,
    validate_hidden,
    validate_rows,
)

#: the served compute capabilities as closed ranges of ``10 * major + minor``: SM100-class parts only.
SUPPORTED_CC_RANGES = ((100, 109),)
SUPPORTED_CC_TEXT = "10.x (SM100-class)"
DSL_FLOOR = (4, 8, 0)
DSL_FLOOR_TEXT = ".".join(str(x) for x in DSL_FLOOR)
#: cc 10.7 only: the oldest DSL compiler observed to assemble ``sm_107a`` (the CUDA 13 flavour of DSL 4.8.0); CUDA 12.9 rejects the target.
SM107_MIN_COMPILER = (13, 4)
#: the alignment of each operand's start address, in bytes: the widest access the kernel makes of it
ALIGN_BYTES = dict(a=VEC * ELEMENT_BYTES, b=VEC * ELEMENT_BYTES, weight_a=VEC * ELEMENT_BYTES, weight_b=VEC * ELEMENT_BYTES, codes=VEC, scales=4)
#: the two output slots of a call, in the order of the returned tuple
OUTPUT_SLOTS = ("codes", "scales")


def cc_supported(cc) -> bool:
    """Whether a ``(major, minor)`` compute capability is one this kernel serves; ``None`` (no CUDA device) is not."""
    if cc is None:
        return False
    code = 10 * int(cc[0]) + int(cc[1])
    return any(lo <= code <= hi for lo, hi in SUPPORTED_CC_RANGES)


def _dsl_version_error() -> Optional[str]:
    """The Rule-7 version gate: the step's own floor (4.8.0) through the one version parser of :mod:`cudnn.frost.buffers`, without
    importing the DSL; None when it serves."""
    installed, _ = cutedsl_state()
    if not installed:
        return f"{NAME} requires nvidia-cutlass-dsl >= {DSL_FLOOR_TEXT}; the CuTe DSL is not installed"
    return cutedsl_requirement_error(NAME, floor=DSL_FLOOR)


def _dsl_target_error(device_cc) -> Optional[str]:
    """The Rule-7 target gate: a version floor does not guarantee the part's target (cc 10.7 needs a DSL build whose target list
    holds ``sm_107a``).  The first gate that imports ``cutlass.base_dsl`` -- call it after :func:`_dsl_version_error` returned None."""
    msg = cutedsl_arch_requirement_error(tuple(device_cc))
    return None if msg is None else f"{NAME}: {msg}"


def dsl_compiler_cuda_version() -> Tuple[int, int]:
    """``(major, minor)`` of the CUDA compiler the installed CuTe DSL bound (its CUDA 12 or CUDA 13 toolchain flavour), from
    ``cutlass.base_dsl.version_info.CUDA_VERSION`` -- the ONE seam the compiler gate reads (tests patch it).  Never
    ``torch.version.cuda`` or ``CUDA_HOME``: neither names the compiler the DSL wheel selected."""
    from cutlass.base_dsl.version_info import CUDA_VERSION

    return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))


def _dsl_compiler_error(device_cc) -> Optional[str]:
    """The Rule-7 compiler gate: on cc 10.7 the CUDA 12.9 flavour rejects the ``sm_107a`` target at compile time although the DSL's
    target list names it, so a compiler below ``SM107_MIN_COMPILER`` is declined here, before JIT, naming what was found."""
    if tuple(device_cc) != (10, 7):
        return None
    found = dsl_compiler_cuda_version()
    if found >= SM107_MIN_COMPILER:
        return None
    need = ".".join(str(x) for x in SM107_MIN_COMPILER)
    return (
        f"{NAME} on compute capability 10.7 requires a CuTe DSL whose compiler is CUDA {need} or later (the sm_107a target); the installed "
        f"DSL compiles with CUDA {found[0]}.{found[1]}, which rejects that target. Install the CUDA 13 toolchain flavour "
        f"(pip install 'nvidia-cutlass-dsl[cu13]>={DSL_FLOOR_TEXT}') under a CUDA 13 driver"
    )


def _dsl_error(device_cc) -> Optional[str]:
    """The DSL gates in order -- installed, the version floor, the part's target, the compiler that assembles it; None when the
    installed DSL serves the part.  Only the last two import the DSL (``cutlass.base_dsl``), after the version gate."""
    msg = _dsl_version_error()
    if msg is None:
        msg = _dsl_target_error(device_cc)
    if msg is None:
        msg = _dsl_compiler_error(device_cc)
    return msg


def resolve_device(device):
    """``device`` as a concrete ``torch.device``: a CUDA device given without an index is the CURRENT one, so it compares with an
    operand's device (always indexed for a CUDA tensor) by type AND index; any other device is kept as given."""
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _knob(name: str, value):
    """A launch knob as given when it is a ``bool`` or ``None``; ``TypeError`` otherwise."""
    if value is None or isinstance(value, bool):
        return value
    raise TypeError(f"{NAME}: {name} must be a bool or None, got {type(value).__name__}")


def make_cfg(hidden, eps, *, pdl=None, pdl_release=None) -> Cfg:
    """The validated config of the entry's constructor arguments (the construction declines, without torch): ``TypeError`` for a
    ``hidden`` that is not an ``int`` or a launch knob that is not a ``bool`` / ``None``; ``ValueError`` for a width outside the
    kernel's structure, an ``eps`` that is not a finite positive float, or ``pdl_release=True`` without ``pdl=True``;
    ``NotImplementedError`` for a structurally valid width the entry does not serve.  ``pdl`` ``None`` is off; ``pdl_release``
    ``None`` follows ``pdl``."""
    hidden = validate_hidden(hidden)
    if hidden not in SERVED_HIDDEN:
        raise NotImplementedError(f"{NAME} serves hidden {', '.join(str(h) for h in SERVED_HIDDEN)} (validated); got hidden {hidden}")
    eps = validate_eps(eps)
    pdl, pdl_release = _knob("pdl", pdl), _knob("pdl_release", pdl_release)
    wait = bool(pdl)
    return cleared(validate_cfg(Cfg(HIDDEN=hidden, EPS=eps, PDL=wait, PDL_RELEASE=wait if pdl_release is None else pdl_release)))


def _touched(cfg: Cfg, rows: int, tensors: Dict[str, Any]) -> Dict[str, Tuple[int, int]]:
    """The half-open byte range a launch of ``rows`` rows touches of each operand in ``tensors`` (by operand name): the bounds of
    the ``a`` / ``b`` views (their row strides included), the ``hidden`` elements of a weight, the live rows of an output."""
    elements = dict(a=None, b=None, weight_a=cfg.HIDDEN, weight_b=cfg.HIDDEN, codes=rows * cfg.WIDTH, scales=rows)
    return {name: init_order.span(t, elements[name]) for name, t in tensors.items()}


def _check_overlap(cfg: Cfg, rows: int, tensors: Dict[str, Any], written, what: str = "") -> None:
    ranges = _touched(cfg, rows, tensors)
    for name in written:
        if name not in ranges:
            continue
        a0, a1 = ranges[name]
        for other, (b0, b1) in ranges.items():
            if other != name and a0 < b1 and b0 < a1:
                raise ValueError(f"{NAME}: {what}{name} must not overlap {other}")


def check_binding(cfg: Cfg, a, b, weight_a, weight_b, codes=None, scales=None, device=None) -> int:
    """The binding checks of a call, run before every launch (compile-cache hits included).  ``TypeError`` for a non-tensor or a
    dtype; ``ValueError`` for an inconsistent device, shape, row stride or alignment, zero rows, or a written operand that
    overlaps another operand; ``NotImplementedError`` for a row count above the served ceiling, an operand that is not
    contiguous where the kernel addresses flat, or an operand whose lazy negative bit is set (``Tensor.is_neg()``: the view's
    values are the negation of the stored bytes, which are what a launch reads and writes; the lazy conjugate bit exists on
    complex dtypes only, and none is served).  Returns ``rows = a.shape[0]``.  ``device`` (an entry's: a concrete CUDA ordinal)
    requires every operand on exactly that device; without it the operands must share ``a``'s.  Host-only metadata arithmetic, no
    device work.  The checks see the operands they are given: an output that is not passed is resolved by the entry, whose call
    checks its own buffers against these operands (:meth:`NormPairQuantDecode.__call__`)."""
    import torch

    hidden, width = cfg.HIDDEN, cfg.WIDTH
    given = (("a", a), ("b", b), ("weight_a", weight_a), ("weight_b", weight_b), ("codes", codes), ("scales", scales))
    tensors = {name: t for name, t in given if not (t is None and name in OUTPUT_SLOTS)}
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{NAME}: {name} must be a torch.Tensor, got {type(t).__name__}")
    want = resolve_device(device) if device is not None else a.device
    whose = "the entry's" if device is not None else "a's"
    for name, t in tensors.items():
        if t.device != want:
            raise ValueError(f"{NAME}: every operand must live on one device, {whose} ({want}); {name} is on {t.device}")
    dtypes = dict(a=torch.bfloat16, b=torch.bfloat16, weight_a=torch.bfloat16, weight_b=torch.bfloat16, codes=torch.float8_e4m3fn, scales=torch.float32)
    for name, t in tensors.items():
        if t.dtype != dtypes[name]:
            raise TypeError(f"{NAME}: {name} must be {dtypes[name]} (kernel-native; callers convert), got {t.dtype}")
    for name, t in tensors.items():
        if t.is_neg():
            raise NotImplementedError(
                f"{NAME} needs {name} without the lazy negative bit (the kernel reads and writes the stored bytes, and the values of such a "
                f"view are their negation; no copy is made); got a tensor with is_neg() set"
            )
    if a.dim() != 2 or a.shape[1] != hidden or a.shape[0] < 1:
        raise ValueError(f"{NAME}: a must be [rows, {hidden}] with at least one row; got {tuple(a.shape)}")
    rows = int(a.shape[0])
    if tuple(b.shape) != (rows, hidden):
        raise ValueError(f"{NAME}: b must be [{rows}, {hidden}], the rows of a; got {tuple(b.shape)}")
    if rows > MAX_ROWS:
        raise NotImplementedError(f"{NAME} serves at most {MAX_ROWS} rows per call; got {rows}")
    for name in ("weight_a", "weight_b"):
        t = tensors[name]
        if tuple(t.shape) not in ((hidden,), (1, hidden)):
            raise ValueError(f"{NAME}: {name} must be [{hidden}] or [1, {hidden}]; got {tuple(t.shape)}")
    for name, columns in (("codes", width), ("scales", 1)):
        t = tensors.get(name)
        if t is not None and (t.dim() != 2 or t.shape[0] < rows or t.shape[1] != columns):
            raise ValueError(f"{NAME}: {name} must be [>= {rows}, {columns}]; got {tuple(t.shape)}")
    for name in ("a", "b"):
        t = tensors[name]
        if int(t.stride(1)) != 1:
            raise NotImplementedError(
                f"{NAME} needs {name} contiguous along its last axis (a row is addressed flat; no copy is made); got strides {tuple(t.stride())}"
            )
        if rows > 1 and int(t.stride(0)) % VEC:
            raise ValueError(
                f"{NAME}: {name} stride[0] = {int(t.stride(0))} elements must be a multiple of {VEC} (a row is whole {VEC * ELEMENT_BYTES}-byte vectors: "
                f"every row starts at a {VEC * ELEMENT_BYTES}-byte aligned address)"
            )
    for name in ("weight_a", "weight_b") + OUTPUT_SLOTS:
        t = tensors.get(name)
        if t is not None and not t.is_contiguous():
            raise NotImplementedError(
                f"{NAME} needs {name} contiguous (the kernel addresses it by flat element; no copy is made); got strides {tuple(t.stride())}"
            )
    loads, why = "for its 128-bit loads", dict(codes="for its 64-bit stores", scales="for its 32-bit stores")
    for name, t in tensors.items():
        align = ALIGN_BYTES[name]
        if t.data_ptr() % align:
            raise ValueError(
                f"{NAME}: {name} must start at a {align}-byte aligned address {why.get(name, loads)}, got data_ptr % {align} = {t.data_ptr() % align}"
            )
    _check_overlap(cfg, rows, tensors, OUTPUT_SLOTS)
    return rows


def check_support(cfg: Cfg, a, b, weight_a, weight_b, codes=None, scales=None, device_cc=None, device=None) -> int:
    """Typed declines without a DSL import: the binding checks of :func:`check_binding` plus the architecture gate
    (``NotImplementedError`` for operands off a CUDA device or a part this kernel does not serve).  ``device_cc`` overrides the
    compute-capability probe (tests).  The DSL gates (installed, version floor, the part's target, its compiler) run in
    :meth:`NormPairQuantDecode.compile`."""
    import torch

    rows = check_binding(validate_cfg(cfg), a, b, weight_a, weight_b, codes, scales, device=device)
    dev = a.device
    if device_cc is None and dev.type != "cuda":
        raise NotImplementedError(f"{NAME} serves CUDA tensors only; the operands are on {dev}")
    cc = tuple(torch.cuda.get_device_capability(dev)) if device_cc is None else tuple(device_cc)
    if not cc_supported(cc):
        raise NotImplementedError(f"{NAME} serves compute capability {SUPPORTED_CC_TEXT}; this device is {cc[0]}.{cc[1]}")
    return rows


def launch_arguments(cfg: Cfg, rows: int, a, b, weight_a, weight_b, codes, scales) -> Tuple[int, ...]:
    """The kernel's runtime arguments of a call as plain ints, in launch order: the six addresses with the row stride in bytes
    behind ``a`` and behind ``b`` (``kernel.norm_pair_quant_decode_f16.OPERANDS``), then the row count.  Call it on checked
    operands (:func:`check_binding`): it reads metadata only."""
    return (
        a.data_ptr(),
        int(a.stride(0)) * ELEMENT_BYTES,
        b.data_ptr(),
        int(b.stride(0)) * ELEMENT_BYTES,
        weight_a.data_ptr(),
        weight_b.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        int(rows),
    )


class NormPairQuantDecode:
    """The step in ONE form, compiled once and shared by every row count: all operands are launch arguments, the row count is a
    runtime argument.  ``hidden`` is the width of each half and ``eps`` the constant of both norms; ``pdl`` / ``pdl_release`` the
    launch knobs (the module docstring).  The device is resolved to a concrete CUDA ordinal at construction, and every operand of
    every launch must live on exactly it.  An entry built for a non-CUDA device (host tests) runs every decline; its compile
    raises the typed decline of the device.  What a row count launches is readable without a launch: :meth:`kernel_symbols_for`,
    :meth:`form_for` and :meth:`launch_shape_for` (the launch facts of :mod:`cudnn.frost.launch_facts`)."""

    def __init__(self, device, hidden: int, eps: float, *, pdl: Optional[bool] = None, pdl_release: Optional[bool] = None):
        self.cfg: Cfg = make_cfg(hidden, eps, pdl=pdl, pdl_release=pdl_release)
        self.device = resolve_device(device)
        self.compiled: Dict[tuple, Any] = {}
        self.buffers: Dict[int, Dict[str, Any]] = {}
        #: the device's records of entry-owned allocations whose initialization may be pending (shared by every entry of the device)
        self._pending = init_order.pending_of(self.device)

    # ---- the form and the compile key ----
    def cfg_for(self, rows: int) -> Cfg:
        """The config a call of ``rows`` rows runs: the entry's ONE config at every served row count (a row count outside
        1 .. 1024 raises its typed decline)."""
        validate_rows(rows)
        return self.cfg

    def key(self) -> tuple:
        """The compile key: plan-time facts only -- the config.  No operand enters the compiled kernel: it takes addresses and
        the two row strides as runtime arguments and the row count as its grid."""
        return (self.cfg,)

    # ---- launch facts (cudnn.frost.launch_facts): three read-only answers per served row count ----
    def _fact_cfg(self, rows) -> Cfg:
        """The config of the row count a launch fact is asked for: ``ValueError`` for a ``rows`` that is not an ``int`` (the
        decline every entry's launch facts give a malformed row count), then the typed declines of :meth:`cfg_for`."""
        if isinstance(rows, bool) or not isinstance(rows, int):
            raise ValueError(f"{NAME}: rows must be an int, got {rows!r}")
        return self.cfg_for(rows)

    def kernel_symbols_for(self, rows: int) -> Tuple[str, ...]:
        """The symbol of the kernel this entry has compiled: a one-element tuple, empty until the entry is compiled.  One
        compiled kernel serves every row count.  The symbol carries the form (``str`` of the config: the width of a half, the
        launch arm and the bits of ``eps``) directly behind the kernel's name, so two forms never share a symbol."""
        self._fact_cfg(rows)
        fn = self.compiled.get(self.key())
        return kernel_symbols(() if fn is None else (fn,), NAME)

    def form_for(self, rows: int) -> Dict[str, Any]:
        """The form of ``rows`` as plain data: the fields of the entry's config.  The compile key is the config alone, so
        nothing else is part of it: the row count is a runtime fact of a launch (:meth:`launch_shape_for`)."""
        return plain_form(self._fact_cfg(rows))

    def launch_shape_for(self, rows: int) -> LaunchShape:
        """``(grid, block, shared memory)`` of the launch of ``rows``: one thread block per row, the config's thread count, and
        the kernel's two shared-memory arrays (per warp two fp32 slots for the pair of row sums and one for the row maximum)."""
        cfg = self._fact_cfg(rows)
        return LaunchShape((int(rows), 1, 1), (cfg.THREADS, 1, 1), cfg.SMEM_BYTES)

    # ---- entry-owned outputs ----
    def outputs(self, rows: int) -> Dict[str, Any]:
        """The entry-owned output buffers of ``rows``: ``codes`` (E4M3 ``[rows, 2 x hidden]``) and ``scales`` (fp32
        ``[rows, 1]``).  Allocated once per row count; see the module docstring for their lifetime and for what is ordered
        behind their allocation.  Returns a copy of the entry's table (the same tensors), without waiting."""
        return dict(self._owned(rows))

    def _owned(self, rows: int) -> Dict[str, Any]:
        """The entry's own table of the pair of ``rows`` rows, allocated on first use.  The allocation's stream work is recorded
        (:mod:`cudnn.frost.init_order`) BEFORE the pair is in the table."""
        rows = validate_rows(rows)
        if rows not in self.buffers:
            import torch

            bufs = dict(
                codes=torch.empty(rows, self.cfg.WIDTH, dtype=torch.float8_e4m3fn, device=self.device),
                scales=torch.empty(rows, 1, dtype=torch.float32, device=self.device),
            )
            init_order.record(self._pending, bufs.values())
            self.buffers[rows] = bufs
        return self.buffers[rows]

    def _launch_writes(self, rows: int, written: Dict[str, Any]) -> Tuple[Tuple[int, int], ...]:
        """The byte ranges a launch of ``rows`` rows WRITES of ``written`` (the resolved outputs by slot): their live rows --
        what the launch is ordered by (:func:`cudnn.frost.init_order.order_behind`)."""
        return tuple(_touched(self.cfg, rows, written).values())

    def _check_entry_owned(self, rows: int, operands: Dict[str, Any]) -> None:
        """The overlap check of :func:`check_binding` for the outputs a call does not pass: the launch writes the entry's own
        buffers of ``rows`` in their place, and a tensor an earlier call returned can come back as an operand.  ``ValueError``
        when such a buffer overlaps another operand of the call.  Before the row count's buffers exist there is nothing to
        check -- what the call then allocates is fresh memory, disjoint from every live tensor.  Host-only pointer arithmetic;
        allocates nothing."""
        owned = self.buffers.get(rows)
        if owned is None:
            return
        entry_owned = {name: t for name, t in owned.items() if operands[name] is None}
        if not entry_owned:
            return
        passed = {name: t for name, t in operands.items() if t is not None}
        try:
            _check_overlap(self.cfg, rows, {**passed, **entry_owned}, tuple(entry_owned), what="the entry-owned ")
        except ValueError as err:
            raise ValueError(
                f"{err} (the output was not passed, so the launch writes the entry's own buffer of {rows} row(s), the tensor earlier "
                f"calls of that row count returned; pass a caller-owned output)"
            ) from None

    # ---- compile ----
    def compile(self, rows: Optional[int] = None) -> None:
        """Plan time: the typed declines of the device, the part and the DSL, then ONE trace-compile of the entry's form (a
        no-op once compiled).  With ``rows`` it also allocates the entry-owned outputs of that row count -- call it for every
        row count before a stream capture, on any stream: a later launch that writes them is ordered behind the allocation's
        stream work.  Needs no operand and, without ``rows``, allocates nothing."""
        if rows is not None:
            validate_rows(rows)
        if self.key() not in self.compiled:
            import torch

            if self.device.type != "cuda":
                raise NotImplementedError(f"{NAME} serves CUDA devices only; the entry's device is {self.device}")
            cc = tuple(torch.cuda.get_device_capability(self.device))
            if not cc_supported(cc):
                raise NotImplementedError(f"{NAME} serves compute capability {SUPPORTED_CC_TEXT}; this device is {cc[0]}.{cc[1]}")
            msg = _dsl_error(cc)
            if msg is not None:
                raise NotImplementedError(msg)
            import cutlass
            import cutlass.cute as cute
            from cutlass.cute.runtime import make_fake_stream

            from .kernel import norm_pair_quant_decode_f16 as mod

            with device_context(self.device):  # a compiled launchable belongs to its device's context
                # plan-time arguments: addresses and the strides are runtime values, the zeros pin their TYPES only
                args = [cutlass.Int64(0)] * len(mod.OPERANDS) + [cutlass.Int32(1)]
                self.compiled[self.key()] = cute.compile(mod.launch, self.cfg, *args, make_fake_stream())
        if rows is not None:
            self._owned(rows)

    # ---- launch ----
    def __call__(self, a, b, weight_a, weight_b, codes=None, scales=None):
        """Launch on torch's current stream of the entry's device; returns ``(codes, scales)`` -- per slot the caller's tensor
        as given, else the entry-owned buffer of this row count.  Compiles on first use.  Every launch re-runs the binding
        checks before the compiled kernel is looked up, the overlap check on the RESOLVED operands (``ValueError``: an
        entry-owned output the launch would write must not overlap another operand; a returned output fed back in needs a
        caller-owned output).  The launch is ordered behind the pending stream work of every entry-owned allocation of the
        device it writes (the module docstring), scoped to the entry's device, and the caller's current device is restored
        behind it."""
        import torch

        cfg = self.cfg
        rows = check_binding(cfg, a, b, weight_a, weight_b, codes, scales, device=self.device)
        self._check_entry_owned(rows, dict(a=a, b=b, weight_a=weight_a, weight_b=weight_b, codes=codes, scales=scales))
        key = self.key()
        if key not in self.compiled:
            self.compile()
        import cuda.bindings.driver as cuda  # behind compile(): its gates decline a host without the DSL by type first
        import cutlass

        with device_context(self.device):
            if codes is None or scales is None:
                owned = self._owned(rows)
                codes = owned["codes"] if codes is None else codes
                scales = owned["scales"] if scales is None else scales
            values = launch_arguments(cfg, rows, a, b, weight_a, weight_b, codes, scales)
            stream = torch.cuda.current_stream(self.device)
            if self._pending:  # empty in the steady state: a warm call does nothing here
                init_order.order_behind(self._pending, stream, self._launch_writes(rows, dict(codes=codes, scales=scales)))
            self.compiled[key](*(cutlass.Int64(value) for value in values[:-1]), cutlass.Int32(values[-1]), cuda.CUstream(stream.cuda_stream))
        return codes, scales


__all__ = ["NormPairQuantDecode", "check_binding", "check_support", "cc_supported", "launch_arguments", "make_cfg"]
