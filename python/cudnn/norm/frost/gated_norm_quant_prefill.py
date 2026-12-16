# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host entry of the gated RMSNorm + quantize PREFILL kernel (``kernel/gated_norm_quant_prefill_f16.py``): validation with typed
declines, the plan-time compile and the one launch.  No DSL and no torch import at module level -- the CuTe DSL is imported
inside :meth:`GatedNormQuantPrefill.compile` after the version / target / compiler gates (python/cudnn/AGENTS.md Rule 7), so a
host without it can still construct the entry and run its declines.  The binding checks (:func:`check_binding`: type, device,
dtype, the lazy negative bit, shape, strides, alignment and overlap of every operand) run before EVERY launch, compile-cache
hits included -- the compile key is the config alone and the kernel takes its operands as addresses, so the host is a launch's
only guard.

The op, per row and per head of 128 elements of two bf16 slabs ``o`` and ``z`` (fp32 arithmetic on the bf16 values)::

    ss     = sum_i o[i]^2                                   the balanced 128-leaf tree, in element order
    inv    = rsqrt( ss / 128 + eps )
    out[i] = bf16( ((o[i] * inv) * weight[i]) * (z[i] / (1 + exp(-z[i]))) )      ONE rounding, nearest-even
    codes  = e4m3( out * (1 / scale) )                      one correctly rounded reciprocal, one multiply; saturating at +-448

A prompt-pass (prefill) entry: the gated norm of a linear-attention layer -- the RMSNorm of the attention output ``o`` per head
under the norm weight as stored (``w``, not ``1 + w``), times ``SiLU(z)`` -- with the static FP8 quantization of the layer
output, the operand an FP8 multiply reads next, in one launch.  The consumer reads ``code * scale``.  THE BYTES ARE THOSE OF THE
DECODE STEP: given the same ``o``, ``z``, ``weight``, ``scale`` and ``eps``, ``out`` and ``codes`` equal the ``out`` and ``qout``
that ``cudnn.GdnDecodeFused`` writes for a request, bit for bit, so a prompt row and a decode row of one sequence agree.  The
sum of a head is that step's tree, not the row tree of ``AddNormQuantDecode``, and not the sum order of ``cudnn.GdnVerifyFused``
or of ``cudnn.ops.gated_rmsnorm_forward``: those are other byte classes.

Two forms, one per entry: ``bf16=False`` writes ``codes``; ``bf16=True`` writes ``out`` and the same ``codes``.  ``quant`` is a
required keyword whose one served word is ``"e4m3_static"``.

Served (declined otherwise, by name): ``heads`` 48 (rows of 48 x 128 = 6144 elements; the head width 128 is not an argument);
``eps`` a finite positive float; ``rows`` 1 .. 16384 (a RUNTIME kernel argument; a longer prompt is several calls); ``o`` and
``z`` bf16 ``[rows, 48, 128]`` or ``[rows, 6144]`` of one row count, each row contiguous, the row stride a multiple of 8 elements
and at least 6144 (the rows of a wider slab bind as they are; the strides are launch arguments, not compile keys); ``weight``
bf16 ``[128]``, contiguous; ``scale`` fp32, one element (0-d or ``[1]``), by contract a finite positive value in
``2**-100 .. 2**100``; ``codes`` E4M3 and, with ``bf16=True``, ``out`` bf16, each ``[>= rows, 48, 128]`` or ``[>= rows, 6144]``,
contiguous, THE CALLER'S buffers (rows past the call's are untouched; the entry owns no output and allocates nothing); ``o``,
``z``, ``weight`` and ``out`` 16-byte aligned (their 128-bit accesses), ``codes`` 8-byte (its 64-bit stores), ``scale`` 4-byte;
every operand on the entry's device; no written operand overlapping another operand; no operand a view with torch's lazy
negative bit (``Tensor.is_neg()``: its values are the negation of the bytes the kernel addresses); a compute capability 10.x
part; a CuTe DSL >= 4.8.0 that holds the part's target and compiles it (cc 10.7: the CUDA 13 toolchain flavour).  A head of
``o`` that holds a NaN or an infinity is outside the arithmetic: a NaN makes every ``out`` of its head NaN; an infinity alone
leaves a NaN at its own element and signed zeros at the head's other elements (the reciprocal root of an infinite sum is zero);
the code of a NaN is unspecified.  Every other head and row is unaffected.
Nothing is checked on the host (Rule 3): ``scale`` is never read there.

The launch is an ordinary launch on ``torch.cuda.current_stream`` of the entry's device, under that device, and the caller's
current device is restored behind it (Rule 5).  It is ordered behind the pending stream work of every entry-owned allocation of
the device it writes (``cudnn.frost.init_order``: a caller may pass another entry's buffer as ``codes`` or ``out``).  Workspace:
none.  The warm path allocates nothing and reads no device memory to the host.
"""

from typing import Any, Dict, Optional, Tuple

from cudnn._torch_stream import device_context  # imports no framework at module level
from cudnn.frost import init_order  # imports no framework at module level
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_compiler_version, cutedsl_requirement_error, cutedsl_state
from cudnn.frost.launch_facts import LaunchShape, kernel_symbols, plain_form

from .kernel.gated_norm_quant_prefill_config import (
    ELEMENT_BYTES,
    HEAD_DIM,
    MAX_ROWS,
    NAME,
    SERVED_HEADS,
    VEC,
    Cfg,
    validate_cfg,
    validate_eps,
    validate_heads,
    validate_quant,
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
ALIGN_BYTES = dict(o=VEC * ELEMENT_BYTES, z=VEC * ELEMENT_BYTES, weight=VEC * ELEMENT_BYTES, scale=4, codes=VEC, out=VEC * ELEMENT_BYTES)
#: the operands a launch writes
WRITTEN = ("codes", "out")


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


def dsl_compiler_cuda_version() -> Optional[Tuple[int, int]]:
    """``(major, minor)`` of the CUDA compiler the installed CuTe DSL bound (its CUDA 12 or CUDA 13 toolchain flavour), or ``None``
    when the DSL build reports none -- the ONE seam the compiler gate reads (tests patch it), answered by the shared probe
    :func:`cudnn.frost.buffers.cutedsl_compiler_version` (``cutlass.base_dsl.version_info.CUDA_VERSION``).  Never
    ``torch.version.cuda`` or ``CUDA_HOME``: neither names the compiler the DSL wheel selected."""
    return cutedsl_compiler_version()


def _dsl_compiler_error(device_cc) -> Optional[str]:
    """The Rule-7 compiler gate: on cc 10.7 the CUDA 12.9 flavour rejects the ``sm_107a`` target at compile time although the DSL's
    target list names it, so a compiler below ``SM107_MIN_COMPILER`` is declined here, before JIT, naming what was found.  A DSL
    build that reports no compiler is not declined (the rule of ``cudnn.frost.buffers.cutedsl_compiler_requirement_error``)."""
    if tuple(device_cc) != (10, 7):
        return None
    found = dsl_compiler_cuda_version()
    if found is None or found >= SM107_MIN_COMPILER:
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


def make_cfg(heads, eps, *, bf16, quant) -> Cfg:
    """The validated config of the entry's constructor arguments (the construction declines, without torch): ``TypeError`` for a
    ``heads`` that is not an ``int`` or a ``bf16`` that is not a ``bool``; ``ValueError`` for a head count outside the kernel's
    structure, an ``eps`` that is not a finite positive float or a ``quant`` outside the vocabulary; ``NotImplementedError`` for
    a structurally valid head count the entry does not serve and for the quantization forms it names but does not serve."""
    heads = validate_heads(heads)
    if heads not in SERVED_HEADS:
        raise NotImplementedError(
            f"{NAME} serves heads {', '.join(str(h) for h in SERVED_HEADS)} (rows of {SERVED_HEADS[0] * HEAD_DIM} elements; validated); got heads {heads}"
        )
    eps = validate_eps(eps)
    if not isinstance(bf16, bool):
        raise TypeError(f"{NAME}: bf16 must be a bool, got {type(bf16).__name__}")
    return validate_cfg(Cfg(HEADS=heads, EPS=eps, BF16_OUT=bf16, QUANT=validate_quant(quant)))


def _rows_shapes(cfg: Cfg, rows) -> str:
    return f"[{rows}, {cfg.HEADS}, {HEAD_DIM}] or [{rows}, {cfg.WIDTH}]"


def _is_rows_shape(cfg: Cfg, t) -> bool:
    """Whether ``t`` is ``[n, HEADS, HEAD_DIM]`` or ``[n, WIDTH]``: one of the two shapes of a slab of rows."""
    return (t.dim() == 3 and tuple(t.shape[1:]) == (cfg.HEADS, HEAD_DIM)) or (t.dim() == 2 and t.shape[1] == cfg.WIDTH)


def _row_is_flat(t) -> bool:
    """Whether a row of ``t`` (one of the two row shapes) is addressed flat: unit stride along the last axis and, with a head
    axis, a head stride of exactly the head width."""
    return int(t.stride(-1)) == 1 and (t.dim() == 2 or int(t.stride(1)) == HEAD_DIM)


def _touched(cfg: Cfg, rows: int, tensors: Dict[str, Any]) -> Dict[str, Tuple[int, int]]:
    """The half-open byte range a launch of ``rows`` rows touches of each operand in ``tensors`` (by operand name): the bounds of
    the ``o`` / ``z`` views (their row strides included), the weight, the one scale, the live rows of an output."""
    elements = dict(o=None, z=None, weight=HEAD_DIM, scale=1, codes=rows * cfg.WIDTH, out=rows * cfg.WIDTH)
    return {name: init_order.span(t, elements[name]) for name, t in tensors.items()}


def check_binding(cfg: Cfg, o, z, weight, scale, codes, out=None, device=None) -> int:
    """The binding checks of a call, run before every launch (compile-cache hits included).  ``TypeError`` for a non-tensor or a
    dtype; ``ValueError`` for a missing or surplus output, an inconsistent device, shape, row count, row stride or alignment,
    zero rows, or a written operand that overlaps another operand; ``NotImplementedError`` for a row count above the served
    ceiling, an operand that is not contiguous where the kernel addresses flat, or an operand whose lazy negative bit is set
    (``Tensor.is_neg()``: the view's values are the negation of the stored bytes, which are what a launch reads and writes).
    Returns ``rows = o.shape[0]``.  ``device`` (an entry's: a concrete CUDA ordinal) requires every operand on exactly that
    device; without it the operands must share ``o``'s.  Host-only metadata arithmetic, no device work."""
    import torch

    if codes is None:
        raise ValueError(f"{NAME}: codes is required (the caller's E4M3 buffer; the entry owns no output)")
    if cfg.BF16_OUT and out is None:
        raise ValueError(f"{NAME}: out is required by the form bf16=True (the caller's bf16 buffer; the entry owns no output)")
    if not cfg.BF16_OUT and out is not None:
        raise ValueError(f"{NAME}: out is not written by the form bf16=False; build the entry with bf16=True to get it")
    tensors = dict(o=o, z=z, weight=weight, scale=scale, codes=codes)
    if cfg.BF16_OUT:
        tensors["out"] = out
    for name, t in tensors.items():
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{NAME}: {name} must be a torch.Tensor, got {type(t).__name__}")
    want = resolve_device(device) if device is not None else o.device
    whose = "the entry's" if device is not None else "o's"
    for name, t in tensors.items():
        if t.device != want:
            raise ValueError(f"{NAME}: every operand must live on one device, {whose} ({want}); {name} is on {t.device}")
    dtypes = dict(o=torch.bfloat16, z=torch.bfloat16, weight=torch.bfloat16, scale=torch.float32, codes=torch.float8_e4m3fn, out=torch.bfloat16)
    for name, t in tensors.items():
        if t.dtype != dtypes[name]:
            raise TypeError(f"{NAME}: {name} must be {dtypes[name]} (kernel-native; callers convert), got {t.dtype}")
    for name, t in tensors.items():
        if t.is_neg():
            raise NotImplementedError(
                f"{NAME} needs {name} without the lazy negative bit (the kernel reads and writes the stored bytes, and the values of such a "
                f"view are their negation; no copy is made); got a tensor with is_neg() set"
            )
    if not _is_rows_shape(cfg, o) or o.shape[0] < 1:
        raise ValueError(
            f"{NAME}: o must be {_rows_shapes(cfg, 'rows')} with at least one row (heads of width {HEAD_DIM}: the head width is not an "
            f"argument); got {tuple(o.shape)}"
        )
    rows = int(o.shape[0])
    if not _is_rows_shape(cfg, z) or z.shape[0] != rows:
        raise ValueError(f"{NAME}: z must be {_rows_shapes(cfg, rows)}, the rows of o in heads of width {HEAD_DIM}; got {tuple(z.shape)}")
    if rows > MAX_ROWS:
        raise NotImplementedError(f"{NAME} serves at most {MAX_ROWS} rows per call (a longer prompt is several calls); got {rows}")
    if tuple(weight.shape) != (HEAD_DIM,):
        raise ValueError(f"{NAME}: weight must be [{HEAD_DIM}] (one weight per column of a head); got {tuple(weight.shape)}")
    if scale.numel() != 1 or scale.dim() > 1:
        raise ValueError(f"{NAME}: scale must be one fp32 element (0-d or [1]); got {tuple(scale.shape)}")
    for name in WRITTEN:
        t = tensors.get(name)
        if t is not None and (not _is_rows_shape(cfg, t) or t.shape[0] < rows):
            raise ValueError(f"{NAME}: {name} must be {_rows_shapes(cfg, f'>= {rows}')} (heads of width {HEAD_DIM}); got {tuple(t.shape)}")
    for name in ("o", "z"):
        t = tensors[name]
        if not _row_is_flat(t):
            raise NotImplementedError(
                f"{NAME} needs every row of {name} contiguous (a row is addressed flat; no copy is made); got strides {tuple(t.stride())}"
            )
        if rows > 1 and (int(t.stride(0)) % VEC or int(t.stride(0)) < cfg.WIDTH):
            raise ValueError(
                f"{NAME}: {name} stride[0] = {int(t.stride(0))} elements must be a multiple of {VEC} and at least {cfg.WIDTH} (rows of whole "
                f"{VEC * ELEMENT_BYTES}-byte vectors that do not overlap)"
            )
    for name in ("weight",) + WRITTEN:
        t = tensors.get(name)
        if t is not None and not t.is_contiguous():
            raise NotImplementedError(
                f"{NAME} needs {name} contiguous (the kernel addresses it by flat element; no copy is made); got strides {tuple(t.stride())}"
            )
    why = dict(scale="for its 32-bit load", codes="for its 64-bit stores", out="for its 128-bit stores")
    for name, t in tensors.items():
        align = ALIGN_BYTES[name]
        if t.data_ptr() % align:
            raise ValueError(
                f"{NAME}: {name} must start at a {align}-byte aligned address {why.get(name, 'for its 128-bit loads')}, got data_ptr % {align} = "
                f"{t.data_ptr() % align}"
            )
    ranges = _touched(cfg, rows, tensors)
    for name in WRITTEN:
        if name not in ranges:
            continue
        a0, a1 = ranges[name]
        for other, (b0, b1) in ranges.items():
            if other != name and a0 < b1 and b0 < a1:
                raise ValueError(f"{NAME}: {name} must not overlap {other}")
    return rows


def check_support(cfg: Cfg, o, z, weight, scale, codes, out=None, device_cc=None, device=None) -> int:
    """Typed declines without a DSL import: the binding checks of :func:`check_binding` plus the architecture gate
    (``NotImplementedError`` for operands off a CUDA device or a part this kernel does not serve).  ``device_cc`` overrides the
    compute-capability probe (tests).  The DSL gates (installed, version floor, the part's target, its compiler) run in
    :meth:`GatedNormQuantPrefill.compile`."""
    import torch

    rows = check_binding(validate_cfg(cfg), o, z, weight, scale, codes, out, device=device)
    dev = o.device
    if device_cc is None and dev.type != "cuda":
        raise NotImplementedError(f"{NAME} serves CUDA tensors only; the operands are on {dev}")
    cc = tuple(torch.cuda.get_device_capability(dev)) if device_cc is None else tuple(device_cc)
    if not cc_supported(cc):
        raise NotImplementedError(f"{NAME} serves compute capability {SUPPORTED_CC_TEXT}; this device is {cc[0]}.{cc[1]}")
    return rows


def launch_arguments(cfg: Cfg, rows: int, o, z, weight, scale, codes, out=None) -> Tuple[int, ...]:
    """The kernel's runtime arguments of a call as plain ints, in launch order: the six addresses with the row stride in bytes
    behind ``o`` and behind ``z`` (``kernel.gated_norm_quant_prefill_f16.OPERANDS``; the address of ``out`` is 0 on the form that
    does not write it), then the row count.  Call it on checked operands (:func:`check_binding`): it reads metadata only."""
    return (
        o.data_ptr(),
        int(o.stride(0)) * ELEMENT_BYTES,
        z.data_ptr(),
        int(z.stride(0)) * ELEMENT_BYTES,
        weight.data_ptr(),
        scale.data_ptr(),
        codes.data_ptr(),
        out.data_ptr() if cfg.BF16_OUT else 0,
        int(rows),
    )


class GatedNormQuantPrefill:
    """The step in ONE form per entry, compiled once and shared by every row count and every admitted row stride: all operands
    are launch arguments, the row count is a runtime argument.  ``heads`` is the head count of a row (heads of width 128) and
    ``eps`` the constant of the norm; ``bf16`` selects the output set (``False``: ``codes``; ``True``: ``out`` and ``codes``) and
    ``quant`` names the quantization (``"e4m3_static"``); both are required keywords.  The device is resolved to a concrete CUDA
    ordinal at construction, and every operand of every launch must live on exactly it.  An entry built for a non-CUDA device
    (host tests) runs every decline; its compile raises the typed decline of the device.  What a row count launches is readable
    without a launch: :meth:`kernel_symbols_for`, :meth:`form_for` and :meth:`launch_shape_for` (the launch facts of
    :mod:`cudnn.frost.launch_facts`)."""

    def __init__(self, device, heads: int, eps: float, *, bf16: bool, quant: str):
        self.cfg: Cfg = make_cfg(heads, eps, bf16=bf16, quant=quant)
        self.device = resolve_device(device)
        self.compiled: Dict[tuple, Any] = {}
        #: the device's records of entry-owned allocations whose initialization may be pending (shared by every entry of the device)
        self._pending = init_order.pending_of(self.device)

    # ---- the form and the compile key ----
    def cfg_for(self, rows: int) -> Cfg:
        """The config a call of ``rows`` rows runs: the entry's ONE config at every served row count (a row count outside
        1 .. 16384 raises its typed decline)."""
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
        compiled kernel serves every row count.  The symbol carries the form (``str`` of the config) directly behind the
        kernel's name, so two forms never share a symbol."""
        self._fact_cfg(rows)
        fn = self.compiled.get(self.key())
        return kernel_symbols(() if fn is None else (fn,), NAME)

    def form_for(self, rows: int) -> Dict[str, Any]:
        """The form of ``rows`` as plain data: the fields of the entry's config.  The compile key is the config alone, so
        nothing else is part of it: the row count and the row strides are runtime facts of a launch."""
        return plain_form(self._fact_cfg(rows))

    def launch_shape_for(self, rows: int) -> LaunchShape:
        """``(grid, block, shared memory)`` of the launch of ``rows``: one thread block per row, the config's thread count, no
        shared memory.  The same on every device and on an entry built without one."""
        cfg = self._fact_cfg(rows)
        return LaunchShape((int(rows), 1, 1), (cfg.THREADS, 1, 1), cfg.SMEM_BYTES)

    # ---- compile ----
    def compile(self, rows: Optional[int] = None) -> None:
        """Plan time: the typed decline of ``rows`` when one is given, the typed declines of the device, the part and the DSL,
        then ONE trace-compile of the entry's form (a no-op once compiled).  Needs no operand and allocates nothing."""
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

            from .kernel import gated_norm_quant_prefill_f16 as mod

            with device_context(self.device):  # a compiled launchable belongs to its device's context
                # plan-time arguments: addresses and the strides are runtime values, the zeros pin their TYPES only
                args = [cutlass.Int64(0)] * len(mod.OPERANDS) + [cutlass.Int32(1)]
                self.compiled[self.key()] = cute.compile(mod.launch, self.cfg, *args, make_fake_stream())

    # ---- launch ----
    def __call__(self, o, z, weight, scale, codes, out=None):
        """Launch on torch's current stream of the entry's device; returns ``(out, codes)`` -- the caller's tensors as given,
        ``out`` being ``None`` on the form ``bf16=False``.  Compiles on first use.  Every launch re-runs the binding checks
        before the compiled kernel is looked up.  The launch is ordered behind the pending stream work of every entry-owned
        allocation of the device it writes (the module docstring), scoped to the entry's device, and the caller's current
        device is restored behind it."""
        import torch

        cfg = self.cfg
        rows = check_binding(cfg, o, z, weight, scale, codes, out, device=self.device)
        key = self.key()
        if key not in self.compiled:
            self.compile()
        import cuda.bindings.driver as cuda  # behind compile(): its gates decline a host without the DSL by type first
        import cutlass

        with device_context(self.device):
            values = launch_arguments(cfg, rows, o, z, weight, scale, codes, out)
            stream = torch.cuda.current_stream(self.device)
            if self._pending:  # empty in the steady state: a warm call does nothing here
                written = dict(codes=codes, out=out) if cfg.BF16_OUT else dict(codes=codes)
                init_order.order_behind(self._pending, stream, tuple(_touched(cfg, rows, written).values()))
            self.compiled[key](*(cutlass.Int64(value) for value in values[:-1]), cutlass.Int32(values[-1]), cuda.CUstream(stream.cuda_stream))
        return out, codes


__all__ = ["GatedNormQuantPrefill", "check_binding", "check_support", "cc_supported", "launch_arguments", "make_cfg"]
