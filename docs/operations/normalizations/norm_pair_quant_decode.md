# Norm Pair + Quantize Decode Step (SM100-class)

**Experimental.** `cudnn.NormPairQuantDecode` (also `cudnn.norm.frost.NormPairQuantDecode`) is two RMSNorms and the
dynamic FP8 quantization of their outputs side by side, under ONE scale per row, at decode-time row counts, as ONE
CuTe DSL launch:

```text
y_a      = bf16( a * rsqrt(mean(a^2) + eps) * (1 + weight_a) )     fp32 arithmetic, one rounding to bf16 (nearest-even)
y_b      = bf16( b * rsqrt(mean(b^2) + eps) * (1 + weight_b) )     the same chain on the second half, under its own weight
amax     = max |y_j|                                               over BOTH halves of the row
scale    = max( amax / 448, fp32(1 / (448 * 512)) )                one fp32 scale per row
codes    = e4m3( clamp(y_j * (1 / scale), -448, 448) )             a's half in columns 0 .. hidden - 1, b's behind it
```

`a` and `b` are `[rows, hidden]` bf16 with `rows` in 1 .. 1024 (a runtime argument) and `hidden` 5120 (fixed at
construction). `weight_a` and `weight_b` are the zero-centred norm weights, `[hidden]` or `[1, hidden]` bf16: the
kernel applies `1 + weight`. `codes` is `float8_e4m3fn` `[rows, 2 * hidden]`, `scales` is fp32 `[rows, 1]`; a consumer
reads `code * scale`. Compute capability 10.x; a CuTe DSL >= 4.8.0.

It is a decode-step entry for an operand that is the concatenation of two normalized halves and is read by an FP8
multiply: both norms and the quantization in one launch. It is a class of its own, not a form of another entry:

- [`cudnn.AddNormQuantDecode`](/operations/Normalizations/add_norm_quant_decode) normalizes ONE slab. A row scale
  formed inside one of its launches covers that slab alone: two launches give each half its own scale, and this entry's
  scale is the maximum over BOTH halves of the row, which is another function.
- [`cudnn.RowQuantizeFp8Decode`](/operations/Pointwise/row_quantize_fp8_decode) applies the same per-row rule to a slab
  that already exists, at the row width that entry serves (17408; the 10240 of this entry is declined there). The
  composition this entry stands for is the bf16 form of `AddNormQuantDecode` on each half, a concatenation, and that
  rule on the result: four steps where this entry is one launch. The last of the four has no public launch at this
  width, so the suite's reference applies the rule on the host to the two norm outputs. The bytes are the same (the
  numerics contract below).

## Numerics contract

The sum tree and the rounding chain are the contract, not a tolerance. Per row, in fp32 on the bf16 operands:

1. Per half, the sum of squares is ONE fixed tree whose shape depends on `hidden` alone: a thread owns eight contiguous
   elements of each half and folds each half's eight with one fused multiply-add per element, in element order, from
   `+0`; the 32 lanes of a warp are summed by a butterfly with offsets 1, 2, 4, 8, 16; the warps (20 at `hidden` 5120)
   by the same butterfly.
2. Per half, `inv = rsqrt( total / hidden + eps )`: an IEEE division by the width, one addition, the part's approximate
   reciprocal square root (`rsqrt.approx.f32`).
3. Per element, `y = bf16( (v * inv) * (1 + weight) )`: `1 + weight` is one fp32 addition, then two multiplications and
   ONE rounding to bf16 (nearest-even). This bf16 value is the normalized value of record: the row maximum and the
   codes are formed from it.
4. `amax` is the maximum of `|y|` over the `2 * hidden` values of the row: exact in any order.
5. `scale = max( div.rn(amax, 448), fp32(1 / (448 * 512)) )` and `inv = div.rn(1, scale)`: two correctly rounded fp32
   divisions and one maximum. The floor is the fp32 value `0x36924925`; it holds for a row whose `amax` is at most
   `2^-9`, a row of zeros included.
6. `code = e4m3( clamp(y * inv, -448, 448) )`: one fp32 multiplication, the clamp, and the nearest-even conversion
   (codes `0x7E` / `0xFE` at the clamp). Element `j` of `a` is byte `j` of the row's codes, element `j` of `b` byte
   `hidden + j`.

Steps 1 to 3 are, per half, the chain of `cudnn.AddNormQuantDecode` in its form `add=False, bf16=True, quant=None`;
steps 4 to 6 are the rule of `cudnn.RowQuantizeFp8Decode` applied to the two normalized halves side by side. The suite
compares every code byte and every scale bit of a call against exactly that composition on the same device, and
against rows whose bytes are decided on the host by construction.

What changes bytes: `hidden` (the tree and the divisor), `eps`, the two weights and the operand values. A value of
EITHER half can set the row's scale and so move the codes of both. What never changes a byte: the row count, a row's
position, the other rows, the row stride of `a` or `b`, `pdl`, `pdl_release`, and who owns an output. A row alone
writes the bytes it writes inside a call of up to 1024 rows.

A NaN or an infinity among a row's normalized values leaves THAT row's codes and scale unspecified; every other row is
unaffected. A half whose squares underflow normalizes against `eps`; a half whose sum of squares overflows fp32
normalizes to zeros, and the other half alone sets the row's scale.

The bytes follow the part's `rsqrt.approx` unit. Equal bytes across GPU architectures are not part of the contract
(see [determinism](/operations/determinism)).

## Usage

```python
import torch
import cudnn

dev = torch.device("cuda", 0)
pair = cudnn.NormPairQuantDecode(dev, 5120, 1e-6)     # one entry per (hidden, eps, launch knobs)
pair.compile(rows)                                    # plan time: typed declines, DSL gates, the compile, outputs(rows)
codes, scales = pair(a, b, weight_a, weight_b)        # codes E4M3 [rows, 10240]; scales fp32 [rows, 1]
codes, scales = pair(a, b, weight_a, weight_b, codes=my_codes, scales=my_scales)   # or into caller-owned buffers
```

`pdl` and `pdl_release` are keyword-only. One compiled kernel serves every row count: all tensors are launch
arguments (addresses and the two row strides) and `rows` is a runtime argument, so no shape enters the compiled
kernel, the compile key is the config alone, and a captured CUDA graph holds pointers, never values. `compile()` needs
no operand. The launch goes to torch's current stream of the entry's device. That device need not be the caller's
current one: the compile and the launch run under the entry's device, and the caller's current device is restored
afterwards. There is no workspace; a warm call allocates nothing and reads no device memory to the host.

| operand | dtype | shape | notes |
| --- | --- | --- | --- |
| `a` | bf16 | `[rows, hidden]`, rows 1 .. 1024 | read only; the first half of a row's codes |
| `b` | bf16 | `[rows, hidden]`, the row count of `a` | read only; the second half; may be the same tensor as `a` |
| `weight_a`, `weight_b` | bf16 | `[hidden]` or `[1, hidden]` | the zero-centred norm weights; read before the wait under `pdl` |
| `codes` (optional) | `float8_e4m3fn` | `[>= rows, 2 * hidden]` | rows past the call's are not written |
| `scales` (optional) | fp32 | `[>= rows, 1]` | rows past the call's are not written |

`a` and `b` are contiguous along their last axis and their row stride is a multiple of 8 elements, so the rows of a
wider slab bind as they are (for example `slab[:, :hidden]`, or one kept token of a `[rows, tokens, hidden]` tensor).
The weights, `codes` and `scales` are contiguous. `a`, `b` and the weights start at a 16-byte aligned address, `codes`
at an 8-byte and `scales` at a 4-byte aligned one. Every operand lives on the entry's device, and no written operand
may overlap another operand.

**Output ownership is per output.** An output the caller passes is the caller's and is returned as given. An output
the caller does not pass is the entry's: one pair per row count (`rows * (2 * hidden + 4)` bytes), allocated by
`compile(rows)` / `outputs(rows)` or at the first call of that row count. Call `compile(rows)` for every row count
before a CUDA-graph capture. Entry-owned outputs are valid until the entry's next call at that row count from ANY host
thread: stream order does not serialize host calls, so two host threads that share one entry pass their own outputs or
build one entry each. The pairs are never freed, so a caller that sweeps many row counts passes its own outputs. An
entry-owned output is an operand of the launch like a passed one, so the overlap rule covers it: a call whose `a`,
`b`, weight or passed output overlaps an entry-owned output that the call does not pass (a tensor an earlier call of
that row count returned, fed back in) is declined with `ValueError` before the launch. To feed a returned output back
in, pass a caller-owned output.

**A launch is ordered behind the initialization of an entry-owned pair.** The pair is allocated on torch's current
stream of the entry's device at that moment, and what that stream still owes its blocks (a fill torch adds under
deterministic algorithms, a write owed to a recycled block) is work of that stream. Every launch that writes bytes of
the pair waits for it on whatever stream it runs and however the tensor reached the call: the entry's own output, or a
tensor taken with `outputs(rows)` and passed back, whole or as a view, at this row count or another, by this entry or
by another entry that orders its launches the same way (through `cudnn.frost.init_order`; rule 16 of
`python/cudnn/frost/README.md` lists the entries that do). The launch stream waits for an event recorded behind the
allocation, without a host wait and without synchronizing a stream or the device, so `compile(rows)` may run on any
stream. A capturing stream cannot wait for an event recorded outside its capture: a captured call that finds the
initialization still pending waits for that one event on the host before its launch. That is set-up, never part of a
replay. Not ordered: a pair allocated inside a stream capture (allocate before the capture). What stays the caller's:
the operands a launch only reads (`a`, `b`, the weights) and the caller's own reads and writes of a returned tensor
outside a call. `outputs(rows)` returns a copy of the entry's table (the same tensors) without waiting.

Everything the entry does not serve is declined by name: `TypeError` for a non-tensor, a dtype, a `hidden` that is not
an `int`, a knob that is not a `bool` or `None`, or a `rows` of `compile` / `outputs` that is not an `int`;
`ValueError` for a width outside the kernel's structure (a multiple
of 256 in 256 .. 8192), an `eps` that is not a finite positive Python `float` or `int`, `pdl_release=True` without
`pdl=True`, a shape, a row stride of `a` or `b` that is not a multiple of 8 elements, an alignment, a device mismatch,
an overlap, an empty call, or a row count asked of a launch fact that is not an `int`; `NotImplementedError` for a
structurally valid width other than 5120, a row count above 1024, a non-contiguous operand, an operand whose lazy
negative bit is set (`Tensor.is_neg()`, for example `.imag` of a conjugated complex tensor: its values are the negation
of the bytes the kernel reads and writes), a device that is not CUDA, a compute capability outside 10.x, and the CuTe
DSL gates (not installed, below 4.8.0, without the part's target, or with a compiler that cannot assemble it). The
operand checks import no DSL module and run before every compile and every launch; the architecture gate and the DSL
gates run in `compile()`, before the kernel module is imported.

## Launch knobs and the caller's obligations

Both knobs default to off and neither changes a byte (the suite compares their bytes).

- `pdl=True`: the launch carries the programmatic-stream-serialization attribute and the kernel issues
  `griddepcontrol.wait` AFTER it has loaded the two weights and BEFORE it reads `a` / `b` or writes anything.
  Obligation: the weights are not written by any launch that may still be running when this one starts (they are
  constants of the layer).
- `pdl_release` (`None` follows `pdl`; `True` needs `pdl=True`): `griddepcontrol.launch_dependents` is the kernel's
  FIRST statement, in front of its own wait. Obligation: every launch that can start before this one completes issues
  its own wait before it reads this launch's outputs and before it writes any operand of this call; such a dependent
  can run beside this kernel AND beside this kernel's predecessor, so what it does in front of its own wait is reads of
  layer constants only.

`pdl=True` alone is release + wait; `pdl=True, pdl_release=False` is wait only. The position of the release differs
from `cudnn.AddNormQuantDecode`, which releases directly behind its own wait. The suite pins both positions in the
kernel's text for every target: the loads of the two weights are the only global accesses in front of the wait, the
loads of `a` and `b` and every store follow it, and the release precedes the wait and every access. With
`CUDNN_FRONTEND_DISABLE_PDL=1` both knobs are cleared at construction.

## Launch facts

The entry states what a row count launches without launching it: three read-only answers, with `cfg_for`'s argument.

| fact | answer |
| --- | --- |
| `kernel_symbols_for(rows)` | the symbol of the entry's compiled kernel as a one-element tuple; empty until the entry is compiled. One compiled kernel serves every row count. The symbol carries the form directly behind the kernel's name -- `cudnn_kernel_cutlass_frost_norm_pair_quant_h5120_release_wait_eps358637bd_...`: the width of a half, the launch arm (`plain`, `wait`, `release_wait`) and the fp32 bits of `eps` -- so two forms whose kernels differ never share a symbol |
| `form_for(rows)` | the form as plain data: the four fields of the entry's config (`HIDDEN`, `EPS`, `PDL`, `PDL_RELEASE`). The compile key is the config alone. A fresh `dict` on every call |
| `launch_shape_for(rows)` | `(grid, block, shared_memory)`: one thread block per row, `hidden / 8` threads, three fp32 slots per warp in two arrays (two slots for the pair of row sums, one for the row maximum) -- `((3, 1, 1), (640, 1, 1), 240)` for three rows |

A row count outside 1 .. 1024 is a typed decline (`ValueError` for one that is not a positive `int`,
`NotImplementedError` past 1024), and none of the three compiles, launches or touches device memory.

## Support matrix

| question | answer |
| --- | --- |
| device | compute capability 10.x; 9.0 and 12.x are declined by type. The kernel's rendering is pinned for the `sm_100a`, `sm_103a` and `sm_107a` targets. Which parts the suite has run on is the entry's row of the [status page](/operations/determinism) |
| rows | 1 .. 1024 per call (runtime argument); 1025 and up declined by name. At most three thread blocks of 640 threads share an SM by the thread limit, and two where the compiled kernel holds more than 32 registers per thread (the compiler decides that, not the config). One scheduling wave therefore holds at most 444 rows on a 148-SM part and 636 on a 212-SM part, and 296 and 424 at two blocks per SM: 1024 rows cross it either way |
| hidden | 5120 per half, fixed at construction (10240 codes per row); another multiple of 256 up to 8192 is declined by name (each width is its own sum tree) |
| forms | one; three launch arms (plain, wait, release + wait) |
| dtypes | bf16 `a` / `b` / weights; E4M3 `codes`; one fp32 scale per row; fp32 arithmetic, rounded once to bf16 in front of the quantization |
| layouts | `a` and `b` rows of a wider slab (row stride a multiple of 8 elements) or contiguous; everything else contiguous; 16-byte aligned inputs, 8-byte `codes`, 4-byte `scales`; no written operand overlapping another |
| determinism | bitwise replay and batch invariance by construction; the verified parts are on the [status page](/operations/determinism) |
| DSL | nvidia-cutlass-dsl >= 4.8.0. For `sm_100a` / `sm_103a` the CUDA 12.9 and CUDA 13.4 compiler flavours of 4.8.0 render the same PTX body and are both served; on cc 10.7 the compiler must be CUDA 13.4 or later (the CUDA 12.9 flavour rejects the `sm_107a` target and is declined by name before JIT) |

Tests: `test/python/norm/frost/test_norm_pair_quant_decode.py` (host declines, the config's limits and tables, the
rendering pinned per target, the launch facts against the configuration arithmetic and against the profiler's record of
a launch, every byte against the composition above, rows decided by construction, one scale over both halves, rows of a
wider slab, output ownership, the bit-neutral arms, the wait behind a predecessor that released early, the release
beside a dependent launch, CUDA-graph replay, an entry on a device that is not the caller's current one) and
`test_norm_pair_quant_decode_determinism.py` (replay, batch invariance, locality, goldens). Source:
`python/cudnn/norm/frost/`.
