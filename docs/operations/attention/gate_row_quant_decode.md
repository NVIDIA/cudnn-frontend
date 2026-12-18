# Attention Gate + Row Quantize Decode Step (SM100-class)

**Experimental.** `cudnn.AttentionGateRowQuantDecode` (also `cudnn.attention_gate.frost.AttentionGateRowQuantDecode`) is the
sigmoid output gate of an attention block fused with the dynamic FP8 quantization of the gated rows, each row under its own
scale, at decode-time row counts, as ONE CuTe DSL launch: the codes and the per-row scales that an FP8 multiply with a
dynamic per-row input scale reads next.

```text
per row (fp32 arithmetic on the bf16 values):
y_j     = bf16( attn_j * sigmoid(gate_j) )             the product in fp32, ONE rounding to bf16 (nearest-even)
amax    = max |y_j|
scale   = max( amax / 448, fp32(1 / (448 * 512)) )     one correctly rounded division; the floor is the bits 0x36924925
inv     = 1 / scale                                    one correctly rounded division
code_j  = e4m3( clamp(y_j * inv, -448, 448) )          one multiplication, then nearest-even to E4M3, saturating
```

`attn` (the attention output) and `gate` (the PRE-sigmoid gate) are `[rows, width]` bf16 with `rows` in 1 .. 160 (a runtime
argument) and `width` 6144 (`heads x head_dim` of the attention output, fixed at construction). The call returns
`(codes, scales)`: `codes` `float8_e4m3fn` `[rows, width]`, one code per element; `scales` fp32 `[rows, 1]`, one scale per
row. A consumer reads `code * scale`. The gated rows themselves are not stored. Compute capability 10.x; a CuTe DSL >= 4.8.0.

It is a decode-step entry and the second class of the attention-gate family. Its neighbours are not the same operation:

- [`cudnn.AttentionGateQuantDecode`](/operations/Attention/gate_quant_decode) gates with the QUOTIENT
  `attn / (1 + exp(-gate))` through the precise exponential and the correctly rounded division, and quantizes under ONE
  static scale the caller passes. This entry gates with the PRODUCT `attn * sigmoid(gate)` through two approximate
  instructions and computes a scale per row from the gated row itself. The two classes share no byte convention: on some
  `(attn, gate)` pairs their gated bf16 values differ, so neither is a reference for the other.
- [`cudnn.RowQuantizeFp8Decode`](/operations/Pointwise/row_quantize_fp8_decode) applies the same per-row FP8 rule to a bf16
  slab that is already stored; this entry applies it to the gated value without storing it.

## Numerics contract

The rounding chain is the contract. It has one approximate part, the gated value `y`, and an exactly specified part behind
it.

**The gated value.** Per element, in fp32 on the bf16 operands: `e = 2^(gate * c)` with `c` the fp32 value of `-log2 e`
(the bits `0xBFB8AA3B`) through `ex2.approx.f32`; `d = e + 1`; `s = 1 / d` through `div.full.f32`; `p = attn * s`; then
`y = bf16(p)`, ONE rounding to nearest-even. The two approximate instructions are each documented within 2 units in the
last place, and their last bits belong to the build's assembler and the part, so `y` is specified against the exact
product `t = attn * sigmoid(gate)` of the bf16 operands, by the value of the gate:

| gate | statement about `y` |
| --- | --- |
| `gate >= -87` | `y` is one of the two bf16 values that bracket `t`, and the nearest one wherever `t` lies farther than `2 (abs(gate) + 5)` fp32 units of `t` from the midpoint between them. From `gate = 16.75` up (`+inf` included) the denominator rounds to 1 and `y = attn` |
| `gate` = -87.5, -88, -88.5 (the bf16 gates whose sigmoid is an fp32 subnormal) | the same statement with `abs(attn) * 2^-148` added to the margin |
| `gate <= -89` (`-inf` included) | the base-2 exponential overflows fp32, the sigmoid is `+0` and `y` is EXACTLY the zero of `attn`'s sign: its code is `0x00` / `0x80` and it adds nothing to the row maximum |

The margin is a statement about the documented bounds of the two instructions, not a measured tolerance. Because `y` is
not stored, the suite asserts the statement on the outputs: every code is the code, under the stored scale's reciprocal,
of a bf16 value the table admits for its element, and the stored scale is the rule's scale of a row maximum formed from
such values. A row whose elements are all decided by the table (every `t` outside its margin) is compared bitwise.

**Behind the gated value** every step is exactly specified, and scale and codes are bitwise the per-row FP8 rule applied
to `y`:

1. `amax = max |y_j|` over the row: exact in any order for a row without a NaN.
2. `scale = max(amax / 448, floor)`: ONE correctly rounded fp32 division and one exact maximum. `floor` is the fp32 bit
   pattern `0x36924925`, the fp32 value of `1 / (448 * 512)`: a row whose maximum is at most `2**-9` has the floor scale.
3. `inv = 1 / scale`: ONE correctly rounded fp32 division (never an approximate reciprocal).
4. `code_j = e4m3(clamp(y_j * inv, -448, 448))`: one fp32 multiplication, rounded to fp32; then the nearest E4M3 value with
   an exact tie going to the even code, saturation at +-448, and the sign kept (a negative value that rounds to zero is the
   code `0x80`).

Stated behaviours: a row whose `attn` is all zeros has the floor scale and the codes of its signed zeros (`0x00` for `+0`,
`0x80` for `-0`), and so does a row whose every gate is at or below -89, with the zero of each `attn` element's sign; once
the row maximum is above `2**-9`, the elements that hold it have the codes of +-448 (`0x7E` / `0xFE`).

A row's bytes are a function of its own `(attn, gate)` values on one part with one compiled kernel: they do not depend on
the row count, on the row's position, on the other rows, on `pdl` / `pdl_release`, or on who owns an output. Equal bytes
across DSL versions or across GPU architectures are not part of the contract: the two approximate instructions may round
differently inside the stated bracket (see [determinism](/operations/determinism)).

A row that holds a NaN or an infinity in `attn`, or a NaN in `gate`, leaves THAT ROW's codes and scale unspecified; every
other row is unaffected. (The row maximum is taken with `max.f32`, which returns the other operand when one is a NaN, and
an infinite maximum gives an infinite scale.) An infinite gate is specified by the table above. Nothing is checked on the
host.

## Usage

```python
import torch
import cudnn

dev = torch.device("cuda", 0)
gate_quant = cudnn.AttentionGateRowQuantDecode(dev, 6144)        # one entry per width and launch arm
gate_quant.compile(rows)                                         # plan time: typed declines, DSL gates, the compile, outputs(rows)
codes, scales = gate_quant(attn, gate)                           # codes E4M3 [rows, 6144]; scales fp32 [rows, 1]
codes, scales = gate_quant(attn, gate, codes=my_codes, scales=my_scales)   # or into caller-owned buffers

chained = cudnn.AttentionGateRowQuantDecode(dev, 6144, pdl=True)  # inside a chain of dependent launches: release + wait
```

`pdl` and `pdl_release` are keyword-only. One compiled kernel serves every row count: the operands cross the launch as
addresses and `rows` is a runtime argument, so no shape, stride or alignment enters the compiled kernel, the compile key is
the config alone, and a captured CUDA graph holds addresses, never values. `compile()` needs no operand and, without
`rows`, allocates nothing. The launch goes to torch's current stream of the entry's device. That device need not be the
caller's current one: the compile and the launch run under the entry's device, and the caller's current device is restored
afterwards. There is no workspace; a warm call allocates nothing and reads no device memory to the host.

| operand | dtype | shape | notes |
| --- | --- | --- | --- |
| `attn` | bf16 | `[rows, width]`, rows 1 .. 160 | read only; contiguous along its last axis; its row stride a multiple of 8 elements (the rows of a wider slab bind as they are); 16-byte aligned |
| `gate` | bf16 | `[rows, width]`, `attn`'s row count | read only; the same layout rules, with a row stride of its own |
| `codes` (optional) | `float8_e4m3fn` | `[>= rows, width]` | contiguous; 8-byte aligned; rows past the call's are not written |
| `scales` (optional) | fp32 | `[>= rows, 1]` | contiguous; 4-byte aligned; rows past the call's are not written |

Every operand lives on the entry's device; no written operand may overlap another operand. The two inputs are only read and
may overlap each other.

**Output ownership is per output.** An output the caller passes is the caller's and is returned as given. An output the
caller does not pass is the entry's: one pair per row count, allocated by `compile(rows)` / `outputs(rows)` or at the first
call of that row count. The pairs are never freed (a pair of `r` rows holds `r * (width + 4)` bytes), so a caller that sweeps
many row counts passes its own outputs. Call `compile(rows)` for every row count before a CUDA-graph capture; it may run on
any stream. The allocation of a pair is stream work of torch's current stream of the entry's device at that moment (the
entry does not initialize the pair, but under deterministic algorithms torch fills it, and its blocks can be recycled ones
that stream still owes a write), and every launch that writes bytes of the pair is ordered behind that work on whatever
stream it runs, however the tensor reached the call: the entry's own output of the row count, or a tensor taken with
`outputs(rows)` and passed back, whole or as a view, by this entry or by another entry that orders its launches the same way
(`cudnn.frost.init_order`; the test is one of addresses). The launch stream waits for an event recorded behind the
allocation; the host does not wait, and no stream and no device is synchronized. A capturing stream cannot wait for an event
recorded outside the capture, so a captured call that finds the work still pending waits for that one event on the host
before its captured launch; a pair allocated before the capture needs no wait once its stream's earlier work is done. A pair
allocated INSIDE a capture is not ordered: allocate before the capture. `outputs(rows)` returns the pair without waiting: a
caller that reads or writes the returned tensors itself, outside a call of an entry, orders that itself. Entry-owned outputs
are valid until the entry's next call at that row count from ANY host thread: stream order does not serialize host calls, so
two host threads that share one entry pass their own outputs or build one entry each. An entry-owned output is an operand of
the launch like a passed one, so the overlap rule covers it: a call whose `attn`, `gate` or passed output overlaps an
entry-owned output that the call does not pass is declined with `ValueError` before the launch.

Everything the entry does not serve is declined by name: `TypeError` for a non-tensor, a dtype (`attn` and `gate` bf16,
`codes` `float8_e4m3fn`, `scales` fp32), a `width` that is not an `int`, a launch knob that is not a `bool` or `None`, or a
`rows` of `compile` / `outputs` that is not an `int`; `ValueError` for a width outside the kernel's structure (a multiple of
256 in 256 .. 8192), `pdl_release=True` without `pdl=True`, a shape (a `gate` whose row count is not `attn`'s included), a
row stride of an input that is not whole 16-byte vectors, an alignment, a device mismatch, an overlap, or an empty call;
`NotImplementedError` for a structurally valid width other than 6144, a row count above 160, an input that is not contiguous
along its last axis, an output that is not contiguous, an operand whose lazy negative bit is set (`Tensor.is_neg()`, for
example `.imag` of a conjugated complex tensor: its values are the negation of the bytes the kernel reads and writes), a
compute capability outside 10.x, and the CuTe DSL gates (not installed, below 4.8.0, without the part's target, or with a
compiler that cannot assemble it). The operand checks import no DSL module and run before every launch; the architecture
gate and the DSL gates run in `compile()`, before the kernel module is imported.

## Launch knobs and the caller's obligations

Both knobs default to off and neither changes a byte (the suite compares their bytes).

- `pdl=True`: the launch carries the programmatic-stream-serialization attribute and the kernel issues
  `griddepcontrol.wait` BEFORE it reads `attn` or `gate` or writes anything; it reads nothing in front of the wait.
- `pdl_release` (`None` follows `pdl`; `True` needs `pdl=True`): `griddepcontrol.launch_dependents` as the kernel's FIRST
  statement, in front of its own wait. Obligation: every launch that can start before this one completes issues its own
  wait before it reads this launch's outputs and before it writes any operand of this call.

`pdl=True` alone is release + wait; `pdl=True, pdl_release=False` is wait only. This differs from
`cudnn.AttentionGateQuantDecode`, whose kernel has a release and no wait. Under `CUDNN_FRONTEND_DISABLE_PDL=1` both knobs
are cleared at construction and the entry compiles and launches the plain arm, explicit knobs included. The suite holds the
positions in the kernel's rendering for every claimed target -- the wait in front of every global load and store, the
release in front of the wait -- and its device cells run the step behind a predecessor that releases its dependents before
it writes an input, and the release with dependent launches on the stream that wait and copy the outputs; each eager and
captured.

## Launch facts

The entry states what a row count launches without launching it: three read-only answers, with `cfg_for`'s argument.

| fact | answer |
| --- | --- |
| `kernel_symbols_for(rows)` | the symbol of the entry's compiled kernel as a one-element tuple; empty until the entry is compiled. One compiled kernel serves every row count. The symbol carries the form directly behind the kernel's name -- `cudnn_kernel_cutlass_frost_attention_gate_row_quant_w6144_release_wait_...`: the width and the launch arm -- so two forms never share a symbol |
| `form_for(rows)` | the form as plain data: the three fields of the entry's config (`WIDTH`, `PDL`, `PDL_RELEASE`). The compile key is the config alone, so nothing else is part of it. A fresh `dict` on every call |
| `launch_shape_for(rows)` | `(grid, block, shared_memory)`: one thread block per row, 768 threads, 96 bytes of shared memory -- `((3, 1, 1), (768, 1, 1), 96)` for three rows. A profiler's kernel record of the launch reads the same three values |

A row count outside 1 .. 160 is a typed decline (`ValueError` for one that is not a positive `int`, `NotImplementedError`
past 160), and none of the three compiles, launches or touches device memory.

## The kernel

One thread block per row. Thread `t` of a block owns ONE vector of eight consecutive elements of its row, the elements
`8 t .. 8 t + 7`: at `width` 6144 a block is 768 threads in 24 full warps. A thread loads its vector of each input with one
128-bit load, forms its eight gated values and their one bf16 rounding in registers, and the maximum magnitude of the
eight; the row maximum is ONE block reduction (`cudnn.frost.tile_dsl.rowwise.block_reduce`, `kind="max"`: a warp maximum,
one shared-memory word per warp, one thread-block barrier, a second warp maximum); every thread then forms the scale and
its reciprocal and stores its eight code bytes with one 64-bit store; thread 0 stores the scale. The kernel has no
mbarrier and no loop; its one shared-memory buffer is written once and read once per launch. A thread block reads its own
row of each input and nothing of another row, and the reduction never leaves the block.

## Support matrix

| question | answer |
| --- | --- |
| device | compute capability 10.x. The kernel compiles for the `sm_100a`, `sm_103a` and `sm_107a` targets with the same synchronization and dependent-launch positions (the suite's rendering cell). cc 10.0 (148 SMs), cc 10.3 (a GB300, 152 SMs) and cc 10.7 (a VR200-class part, 212 SMs) each have a recorded device run of the functional module and of the determinism suite with goldens of one runtime. An entry on a device that is not the caller's current one has not run on any part (the case needs two visible devices). 9.0 and 12.x are declined by type |
| rows | 1 .. 160 per call (runtime argument); 161 and up declined by name. At most two thread blocks of 768 threads share an SM (the thread limit; the compiled kernel's registers can bind first). The kernel holds no state between thread blocks |
| width | 6144, fixed at construction; another multiple of 256 up to 8192 is declined by name |
| forms | one kernel body; three launch arms (plain, wait, release + wait) |
| dtypes | bf16 `attn` / `gate`; E4M3 `codes`; fp32 `scales`; fp32 arithmetic, the gated value rounded once to bf16 |
| layouts | `attn`, `gate`: rows of a slab whose row stride is whole 16-byte vectors, 16-byte aligned; contiguous outputs (`codes` 8-byte, `scales` 4-byte aligned); no written operand overlapping another |
| determinism | by construction a row's bytes are a function of its own values (replay, batch invariance); verified on cc 10.0, cc 10.3 and cc 10.7 with goldens of one runtime each (the [status page](/operations/determinism)) |
| backward | none: a decode step |
| DSL | nvidia-cutlass-dsl >= 4.8.0. On cc 10.7 the compiler must be CUDA 13.4 or later (the CUDA 12.9 flavour rejects the `sm_107a` target and is declined by name before JIT). The rendering cell ran under the CUDA 13.4 and the CUDA 12.9 flavour of 4.8.0, and the device cells ran on cc 10.0 under both and on cc 10.3 and cc 10.7 under the CUDA 13.4 flavour; other DSL versions, and the CUDA 12.9 flavour on cc 10.3, are served unverified |

Tests: `test/python/attention_gate/frost/test_gate_row_quant_decode.py` (the width's structure and thread plan, the host
declines, the order behind an entry-owned allocation, the gates, the launch facts against the configuration arithmetic and
against the profiler's record of a launch, the kernel's rendering per claimed target, the reference's own zones and
encoder and the wrong gated values it refuses, pairs on which the other gate class's quotient is not this class's value,
and the device cells: the reference above at 1 .. 160 rows; every bf16 gate value in rows of consecutive values, where
an element shows in its code only while its gated value is above about `2^-19` of its row's largest, so those rows
observe the gates from -17 up; every gate from -8 down to -88.5 in a row of its own, whose scale and codes are those of
that one gate; every gate at or below -89 under the largest finite `attn`; rows whose bytes are stated as literals; the
gates beside -89; the rows of a wider slab and a repeated row, rows with a NaN or an infinity, output ownership, the
bit-neutral arms, the wait behind a predecessor that released early, the release beside a dependent launch, CUDA-graph
replay, the warm path, a warm launch behind a pending allocation on another stream) and
`test_gate_row_quant_decode_determinism.py` (replay, batch invariance, locality, goldens). Source:
`python/cudnn/attention_gate/frost/`.
