# FP4 Row Quantization Decode Step (SM100-class)

**Experimental.** `cudnn.RowQuantizeFp4Decode` (also `cudnn.row_quantize.frost.RowQuantizeFp4Decode`) quantizes the rows of a
bf16 slab to block-scaled FP4 (NVFP4) under a global scale, at decode-time row counts, as ONE CuTe DSL launch: the codes and the
block scales that a block-scaled FP4 multiply reads next, in that multiply's layout.

```text
per block of sixteen consecutive elements of a row (fp32 arithmetic on the bf16 values):
amax        = max |x_j|
scale byte  = e4m3( scale * (amax * fp32(1/6)) )      nearest-even, saturating at 448; `value` is the byte's fp32 value
encode      = 0  when value == 0,  else  rcp( value * rcp(scale) )
code_j      = e2m1( x_j * encode )                    nearest-even on {0, 0.5, 1, 1.5, 2, 3, 4, 6}, saturating at +-6, sign kept
```

`x` is `[rows, width]` bf16 with `rows` in 1 .. 8192 (a runtime argument) and `width` 5120 or 17408 (fixed at construction).
`scale` is
the GLOBAL scale of the operand: one fp32 element (0-d or `[1]`), the reciprocal of the consuming multiply's static input
scale. The call returns `(codes, scales)`: `codes` uint8 `[rows, width / 2]`, two codes per byte with the even element in the
low nibble; `scales` `float8_e4m3fn` `[ceil(rows / 128) * 128, width / 16]`, one block scale per sixteen elements in the
128 x 4 scale layout over (rows, blocks). A consumer reads `code * block_scale / scale`. Compute capability 10.x -- width
17408 on compute capability 10.0 and 10.7 only (the support matrix below); a CuTe DSL >= 4.8.0.

With `source="swiglu"` the entry forms the values it quantizes from the two halves of a gate / up product in the same
launch: `x` is then `[rows, 2 x width]` and the quantized row is `bf16(silu(gate) * up)`
([the gate / up source](#the-gate--up-source)).

It is a decode-step entry. Two neighbours of this library do related work and are not the same operation:

- [`cudnn.ops.nvfp4_block_scale_quantize_forward`](/operations/BlockScaling/nvfp4_block_scale_conversion) converts whole 128-row bands
  (`M` a multiple of 128) with a caller workspace and another rounding rule: it multiplies every element by the encode scale
  first and takes the block maximum of the products. Its bytes are not this entry's. Use it to convert a stored tensor; use
  this entry for the rows of a decode step or of one prompt, 1 .. 8192 of them, inside a chain of dependent launches.
- The NVFP4 form of [`cudnn.AddNormQuantDecode`](/operations/Normalizations/add_norm_quant_decode) writes the SAME codes and
  the same block scales for the bf16 rows it normalizes (the suite holds that equality by raw bytes): a caller whose rows come
  out of that step can take its codes directly; a caller whose rows come from elsewhere uses this entry.
- [`cudnn.SwigluFp4Decode`](/operations/Matmul/gemm_fusions/swiglu_fp4_decode) quantizes its gate / up product in the launch that forms it,
  17408 values a row at its default geometry. This entry at width 17408 follows the same convention on bf16 rows a caller
  already holds: the suite compares the two kernels' codes and block scales by raw bytes on rows whose scaled values sit
  exactly on the rounding midpoints. The gate / up source of this entry is for a caller that holds the gate and up values
  as bf16, the output of another multiply: its values start from those bf16 operands, so its bytes are this page's contract.

## Numerics contract

The rounding chain is the contract, not a tolerance. It is the block-scale convention with a global scale that this library
implements as `cudnn.frost.tile_dsl.pointwise.nvfp4_block_scale_global`. Per block of sixteen elements:

1. `amax = max |x_j|` over the block: exact in any order for a block without a NaN.
2. `s = scale * (amax * fp32(1/6))`: TWO fp32 multiplications in that association -- `amax * fp32(1/6)` first, the constant
   as the bit pattern `0x3E2AAAAB`.
3. The block scale is `s` rounded to E4M3 (nearest-even, saturating at 448). The stored byte is that code; `value` is its
   fp32 value.
4. The encode scale is `0` when `value` is zero, else `rcp( value * rcp(scale) )`, where `rcp` is the part's approximate
   reciprocal (`rcp.approx.ftz.f32`).
5. `code_j = e2m1( x_j * encode )`: one fp32 multiplication per element, then nearest on the E2M1 grid with ties to the
   even code, saturation at +-6 and the sign kept (a negative value that rounds to zero is the code 8).

What changes bytes: the sixteen values of a block and the value of `scale`. What never changes a byte: the row count, a row's
position, the other rows, the other blocks of the row, which of a row's thread blocks a block belongs to, `pdl`,
`pdl_release`, and who owns an output. A row alone writes the
bytes it writes inside a call of up to 8192 rows. A block scale's POSITION in the scale buffer follows the row index (the
layout); its value does not.

Stated behaviours: a zero block has scale byte 0 and the codes of its signed zeros (0 for `+0`, 8 for `-0`); a block whose
scale rounds to the zero code although the block is not zero encodes as zeros with the elements' signs; a block whose scale
saturates at 448 encodes its largest elements at +-6.

Against a reference written from the definition above, every block scale is BITWISE the reference's, and every code is one
of at most two adjacent codes around the exact quotient `x * scale / block_scale` (the bound of the two approximate
reciprocals, `5 x 2^-23` relative) -- one code wherever the quotient is not within that bound of an E2M1 rounding midpoint.
Where `scale` and a block's scale value are powers of two, both reciprocals are exact and the codes are bitwise
`e2m1(x * scale / block_scale)`.

`scale` is by contract a finite positive fp32 in `2**-100 .. 2**100`. Its value is never read on the host: outside that range
the reciprocal chain overflows or flushes. A block that holds a NaN or an infinity leaves THAT BLOCK's codes and scale
unspecified; every other block of the row and every other row is unaffected. (The block maximum is taken with `max.f32`,
which returns the other operand when one is a NaN; the NVFP4 form of `cudnn.AddNormQuantDecode` keeps the NaN. The two write
the same bytes for every block without a NaN and may differ on a block that holds one.)

The codes follow the part's `rcp.approx.ftz` unit. Equal bytes across GPU architectures are not part of the contract; a code
at an exact rounding tie under a block scale that is not a power of two follows the approximate reciprocal (see
[determinism](/operations/determinism)).

## The gate / up source

`source="swiglu"` (keyword-only; `None`, the default, is everything above) makes the entry form the values it quantizes
from the two halves of a gate / up product, in the same launch and in registers. Nothing of the product is stored.

```text
x_j = bf16( silu(gate_j) * up_j )        silu(g) = g / (1 + 2^(g * fp32(-log2 e)));  ONE rounding to bf16
```

`x` is then `[rows, 2 x width]` bf16: `[rows, 34816]` at width 17408, the one width the source is served at. A row of `x`
is tiles of 128 columns: columns `128 t .. 128 t + 63` hold the gate values of channels `64 t .. 64 t + 63`, columns
`128 t + 64 .. 128 t + 127` the up values of the same 64 channels -- the column order of a product on a weight whose rows
are interleaved the way [`cudnn.SwigluFp4Decode`](/operations/Matmul/gemm_fusions/swiglu_fp4_decode) takes them. `width`
stays the width of the QUANTIZED row: `codes`, `scales`, the scale layout, the launch shape and the row ceiling read as
above, and only `x` is twice as wide.

The rounding points, in order:

1. The SiLU of the decode convention (`cudnn.frost.tile_dsl.pointwise.silu_ex2_div_approx`): an fp32 multiply of the gate
   by `fp32(-log2 e)` (the bit pattern `0xBFB8AA3B`), the part's approximate exponential (`ex2.approx.ftz.f32`), an fp32
   add of 1, and the part's approximate division of the gate by that sum (`div.approx.f32`).
2. ONE fp32 multiply by the up value.
3. ONE nearest-even rounding of that product to bf16. These sixteen bf16 values are the block.
4. The chain of the [numerics contract](#numerics-contract) on them, unchanged.

What that pins:

- From a gate of 16.75 up, the fp32 sum of step 1 is exactly 1, the SiLU is the gate itself and the value is the exact
  product `gate * up` rounded ONCE to bf16, a tie to the even neighbour. There the source writes the bytes the default
  source writes on those rounded products (the suite compares the two by raw bytes, ties of the rounding included).
- Below 16.75, for a gate above -80 and a product that is zero or of magnitude at least `2^-100`, the fp32 product is within
  a relative `(6 + |gate|) x 2^-23` of the exact `silu(gate) * up` -- the documented bounds of the two approximate
  instructions and the fp32 roundings. The value is the bf16 value nearest the exact product, or either neighbour where the
  exact product sits within that bound of a rounding midpoint.
- No bound is stated outside that domain: a gate of -80 or below, where the exact SiLU is of magnitude below `2^-109`, or a
  non-zero product of magnitude below `2^-100`. From a gate of about -87.3 to about -88.7 the division's operand is outside
  its accuracy range and the SiLU is a zero or a value of magnitude below `2^-119`; below about -88.7 it is a negative zero.
- A zero gate gives a zero of the up value's sign (of the opposite sign under a negative zero gate), and a zero block has
  scale byte 0 as above.

A block is unspecified when one of its sixteen values is not finite: a NaN or an infinity among its gate or up values, or
FINITE operands whose product leaves the bf16 range (`|silu(gate) * up|` from `(2 - 2^-8) x 2^127` up rounds to an
infinity: `gate = up = 2^64`). Every other block of the row and every other row is unaffected. The largest finite results
are served: `2^127` and the largest finite bf16 value as products of `2^64`-sized factors encode like the same values under
the default source.

What changes a block's bytes under this source: its sixteen gate values, its sixteen up values and the value of `scale`.
The row count, the row's position and neighbours, the launch knobs and the owner of an output change nothing, as above.

The overlap rule reads the bytes a launch touches, which of `x` are all `rows x 2 x width` elements here: an output that
lies over the second half of `x` is declined like one over the first.

The source has its own list of compute capabilities (`SOURCE_CC` of the entry): compute capability 10.0 and 10.7. The
width's list records device tests of the default source and does not stand in for it: on a part outside the source's list the entry
constructs, `compile()` or the first call declines by name (the text names the listed compute capabilities, the part, and
what lists a compute capability for a source), and the part keeps serving the default source.

The source also has its own compiler gate (`SOURCE_MIN_COMPILER` of the entry): it is served under a CuTe DSL whose compiler
is CUDA 13.4 or later -- the compiler its device tests ran with -- on every part of its list. Under an older compiler (the
CUDA 12.9 flavour of the DSL) the entry constructs and `compile()` or the first call declines the source by name before JIT;
the text names the compiler the source is qualified with, the one found and the package flavour to install. The default
source keeps the compiler gate of the [support matrix](#support-matrix): on compute capability 10.0 it is served under both
flavours.

## Usage

```python
import torch
import cudnn

dev = torch.device("cuda", 0)
quantize = cudnn.RowQuantizeFp4Decode(dev, 5120)             # one entry per width and launch arm
quantize.compile(rows)                                       # plan time: typed declines, DSL gates, the compile, outputs(rows)
codes, scales = quantize(x, scale)                           # codes uint8 [rows, 2560]; scales E4M3, 128 x 4 layout
codes, scales = quantize(x, scale, codes=my_codes, scales=my_scales)   # or into caller-owned buffers

chained = cudnn.RowQuantizeFp4Decode(dev, 5120, pdl=True)    # inside a chain of dependent launches: wait + release
wide = cudnn.RowQuantizeFp4Decode(dev, 17408)                # codes uint8 [rows, 8704]; two thread blocks a row

gate_up = cudnn.RowQuantizeFp4Decode(dev, 17408, pdl=True, source="swiglu")
codes, scales = gate_up(gate_and_up, scale)                  # gate_and_up bf16 [rows, 34816]; the codes of bf16(silu(gate) * up)
```

`pdl`, `pdl_release` and `source` are keyword-only. One compiled kernel serves every row count: all tensors are launch arguments, the
slabs are bound with a runtime extent and `rows` is a runtime argument, so no shape enters the compiled kernel, the compile
key is the config alone, and a captured CUDA graph holds pointers, never values. `compile()` needs no operand. The launch
goes to torch's current stream of the entry's device. That device need not be the caller's current one: the compile and the
launch run under the entry's device, and the caller's current device is restored afterwards. There is no workspace; a warm
call allocates nothing and reads no device memory to the host.

| operand | dtype | shape | notes |
| --- | --- | --- | --- |
| `x` | bf16 | `[rows, width]`, rows 1 .. 8192; `[rows, 2 x width]` under the gate / up source | read only |
| `scale` | fp32 | one element (0-d or `[1]`) | the global scale; read before the wait under `pdl` |
| `codes` (optional) | uint8 | `[>= rows, width / 2]` | two codes per byte, the even element in the low nibble |
| `scales` (optional) | `float8_e4m3fn` | `[>= ceil(rows / 128) * 128, width / 16]` | the 128 x 4 scale layout over (rows, blocks) |

Every operand is contiguous, starts at a 16-byte aligned address (`scale`: 4-byte) and lives on the entry's device; no
written operand may overlap another operand.

**The scale layout.** Bands of 128 rows follow one another; a band is one 512-byte atom per four scale columns; inside an
atom the byte of scale `(row, column)` is `(row % 32) * 16 + ((row // 32) % 4) * 4 + column % 4`. At `width` 5120 a row has
320 block scales, 80 whole atoms per band; at `width` 17408, 1088 block scales, 272 whole atoms per band: the buffer has no
padded column, and its rows past the call's row count up to the next multiple of 128 are padding.

**Output ownership is per output.** An output the caller passes is the caller's and is returned as given; rows past the
call's are never written. An output the caller does not pass is the entry's: one pair per row count, `scales` zero-filled,
allocated by `compile(rows)` / `outputs(rows)` or at the first call of that row count. `compile()` without a row count
allocates the pair of ONE row (`width / 2` code bytes and one 128-row scale band): the compile binds it, also for a caller that
passes its own outputs on every call. Call `compile(rows)` for every row
count before a CUDA-graph capture; it may run on any stream. The initialization of a pair is stream work of torch's current
stream of the entry's device at that moment -- the allocation, the zero-fill of `scales`, a fill torch adds to `codes` under
deterministic algorithms, a write the stream still owes a recycled block -- and every launch that writes bytes of the pair is
ordered behind it on whatever stream it runs, however the tensor reached the call: the entry's own output of the row count, a
tensor taken with `outputs(rows)` and passed back as an explicit output, whole or as a view, at this row count or another, by
this entry or by another entry that orders its launches the same way (through `cudnn.frost.init_order`; rule 16 of
`python/cudnn/frost/README.md` lists the entries that do and those that do not yet); the test is one of addresses. The
launch stream waits for an event recorded behind the
initialization, without a host wait and without synchronizing a stream or the device; on the allocating stream itself the
event is already behind the launch and the wait is free, and a stream that was given the raw handle of a destroyed
allocating stream waits like any other. A capturing stream cannot wait for an event recorded outside the capture, so a
captured call that finds the initialization still pending waits for that one event on the host before its captured launch.
That is set-up, never part of a replay, and a pair allocated before the capture needs no wait once its stream's earlier work
is done (`torch.cuda.graph` synchronizes the device when it is entered; a raw capture does not). Not ordered: a pair
allocated inside a stream capture (nothing is recorded; its fill is part of that graph and runs at each replay). An
allocation on the legacy default stream while a blocking stream of another host thread captures raises torch's error:
allocate before that capture or on a stream of your own. Once a call
has seen an initialization complete nothing is kept of it and a warm call does nothing for it; while one is pending on the
device, every call of every such entry on that device reads the device's records. `outputs(rows)` returns a copy of the
entry's table (the same tensors) without waiting: a caller that reads or writes the returned tensors itself, outside a call of
an entry, while their initialization may be pending, does that on the stream that was current when they were allocated, or
orders its own stream behind that one; the operands a launch only reads (`x`, `scale`) stay the caller's too. Entry-owned
outputs are valid
until the entry's next call at that row count from ANY host thread: stream order does not serialize host calls, so two host
threads that share one entry pass their own outputs or build one entry each. The entry's first use is not serialized either:
`compile()` -- and `compile(rows)` or `outputs(rows)` for every row count whose entry-owned pair is used -- runs in one host
thread before another thread uses the entry. The per-row-count pairs are never freed, so a caller that sweeps many row counts
passes its own outputs. An
entry-owned output is an operand of the launch like a passed one, so the overlap rule covers it: a call whose `x`, `scale` or
passed output overlaps an entry-owned output that the call does not pass is declined with `ValueError` before the launch.

**The kernel writes the live rows' scale bytes only.** An entry-owned scale buffer is zero in its padded rows. A caller-owned
`scales` buffer serves one row count, or its owner clears it when the row count shrinks: after a call with more rows, a call
with fewer leaves the earlier call's bytes in the rows between the new `rows` and `ceil(rows / 128) * 128`.

Everything the entry does not serve is declined by name: `TypeError` for a non-tensor, a dtype (`x` bf16, `scale` fp32,
`codes` uint8, `scales` `float8_e4m3fn`), a `width` that is not an `int`, a launch knob that is not a `bool` or `None`, a
`source` that is not a `str` or `None`, or a
`rows` of `compile` / `outputs` that is not an `int`; `ValueError` for a width outside the kernel's structure (a multiple of
512 in 512 .. 16384, or a multiple of 1024 above 16384 up to 32768), `pdl_release=True` without `pdl=True`, a `source` other
than `None` and `"swiglu"`, a shape, an
alignment, a device mismatch, an overlap, or an empty call; `NotImplementedError` for a structurally valid width other than
5120 and 17408, the gate / up source at a width other than 17408, width 17408 on a compute capability it is not listed for
(the entry constructs there and `compile()` or the
first call declines; the text names the listed compute capabilities, the part, and what lists a compute capability for a
width), the gate / up source on a compute capability it is not listed for (the same way, by the source's own list), a row
count above 8192, a non-contiguous operand, a
compute capability outside 10.x, and the CuTe DSL gates (not installed, below 4.8.0, without the part's target, with a
compiler that cannot assemble it, or -- under the gate / up source -- with a compiler older than CUDA 13.4, the one the source
is qualified with). The operand checks import no DSL module and run before every compile and every launch; the
architecture gate, the capability list of the width or of the source and the DSL gates run in `compile()`, in that order,
before the kernel module is imported.

## Launch knobs and the caller's obligations

Both knobs default to off and neither changes a byte (the suite compares their bytes).

- `pdl=True`: the launch carries the programmatic-stream-serialization attribute and the kernel issues
  `griddepcontrol.wait` AFTER it has loaded `scale` and BEFORE it reads `x` or writes anything. Obligation: `scale` is not
  written by any launch that may still be running when this one starts (it is a constant of the layer).
- `pdl_release` (`None` follows `pdl`; `True` needs `pdl=True`): `griddepcontrol.launch_dependents` directly behind this
  kernel's OWN wait; on this entry the release never precedes the wait. Obligation: every launch that can start before this
  one completes issues its own wait before it reads this launch's outputs and before it writes any operand of this call.

`pdl=True` alone is wait + release; `pdl=True, pdl_release=False` is wait only. The suite pins the wait's position in the
kernel's text for every target -- the load of `scale` is the only global access in front of it, the loads of `x` and both
stores follow it, and the release is the next instruction -- and on a device it runs the step behind a predecessor that
releases its dependents before it writes `x`, and the release with dependent launches on the stream that wait and copy the
outputs; each eager and captured.

## Launch facts

The entry states what a row count launches without launching it: three read-only answers, with `cfg_for`'s argument.

| fact | answer |
| --- | --- |
| `kernel_symbols_for(rows)` | the symbol of the entry's compiled kernel as a one-element tuple; empty until the entry is compiled. One compiled kernel serves every row count. The symbol carries the form directly behind the kernel's name -- `cudnn_kernel_cutlass_frost_row_quantize_fp4_w5120_wait_release_...`: the width and the launch arm, with the source between them under the gate / up source (`..._fp4_w17408_swiglu_wait_release_...`) -- so two forms never share a symbol |
| `form_for(rows)` | the form as plain data: the four fields of the entry's config (`WIDTH`, `PDL`, `PDL_RELEASE`, `SOURCE`; `SOURCE` is `None` for the default source and `"swiglu"` for the gate / up source). The compile key is the config alone, so nothing else is part of it. A fresh `dict` on every call |
| `launch_shape_for(rows)` | `(grid, block, shared_memory)`: `rows` x the thread blocks of a row, `width / 16` threads per row, no shared memory -- `((3, 1, 1), (320, 1, 1), 0)` for three rows at width 5120, `((3, 2, 1), (544, 1, 1), 0)` at width 17408, under either source. A profiler's kernel record of the launch reads the same three values |

A row count outside 1 .. 8192 is a typed decline (`ValueError` for one that is not a positive `int`, `NotImplementedError`
past 8192), and none of the three compiles, launches or touches device memory.

## The kernel

One thread per block of sixteen elements. A thread block holds at most 1024 threads, so a row up to 16384 wide is one thread
block (320 threads at `width` 5120) and a wider row is two thread blocks of half its blocks each (2 x 544 threads at `width`
17408): the grid is `(rows, thread blocks of a row)`, and a thread's block of the row is `block_idx.y * threads +
thread_idx`. The compiled kernel of a one-thread-block width does not read `block_idx.y`: its text is the same with and
without the wider form. A thread loads its sixteen values with two 128-bit loads, forms the block maximum in registers, the
block scale and the encode scale, stores the block's eight code bytes with one 64-bit store and its scale byte with one byte
store. No value crosses a thread, and so none crosses a thread block: the kernel has no barrier, no warp shuffle and no shared
memory, and the two thread blocks of a row write disjoint bytes. The global scale is read in front of the dependent-launch
wait.

Under the gate / up source a thread loads its sixteen gate values and its sixteen up values with four 128-bit loads: the
gate values of block `b` of a row start at element `16 b + 64 (b // 4)` of that row of `x`, its up values 64 elements
behind them, so the four loads of a row's threads read every element of the row of `x` once. The SiLU, the multiply and the
one rounding per element run in registers, and the kernel continues as above: the same two stores, no barrier, no warp
shuffle, no shared memory. The source is a compile-time choice of the config: the compiled kernels of the default source
are byte for byte the kernels without it.

## Support matrix

| question | answer |
| --- | --- |
| device | compute capability 10.x; validated on cc 10.0. The kernel's rendering is pinned for the `sm_100a`, `sm_103a` and `sm_107a` targets at both widths, and from the kernel's entry on the `sm_103a` and `sm_107a` renderings are the `sm_100a` text: at width 5120 cc 10.3 and cc 10.7 are admitted on that basis and have not run on a device, and any other 10.x minor is admitted by the range alone. Width 17408 is served on the compute capabilities of the entry's `WIDTH_CC` (10.0 and 10.7); a compute capability is listed for a width once the entry's device tests at that width have passed on it (what has run on a device is in the [status page](/operations/determinism) and its test report). Every other 10.x part, cc 10.3 among them, declines that width by name, the decline says what would list the part, and the part keeps serving width 5120. The gate / up source is served on the compute capabilities of the entry's `SOURCE_CC` (10.0 and 10.7), listed the same way by the device tests of that source; every other 10.x part declines the source by name and keeps serving the default source. 9.0 and 12.x are declined by type |
| rows | 1 .. 8192 per call (runtime argument); 8193 and up declined by name. The ceiling is one prompt of 8192 tokens, a row per token: the one compiled kernel serves a decode step's row counts and a prompt's. Six thread blocks of 320 threads share an SM, so one scheduling wave holds 888 rows on a 148-SM part and 1,272 on a 212-SM part: the 1024-row call crosses a wave on a part of at most 170 SMs, the 8192-row call crosses six to nine on every part. At width 17408 three thread blocks of 544 threads share an SM and a row is two of them: one wave holds 222 rows on a 148-SM part and 318 on a 212-SM part. The kernel holds no state between thread blocks. The suite runs 8192 and 8191 rows in one call at width 5120 and 8192 rows in one call at width 17408 |
| width | 5120 or 17408, fixed at construction. The kernel's structure holds a multiple of 512 up to 16384 (one thread block a row) and a multiple of 1024 above that up to 32768 (two); a structurally valid width that is not served is declined by name |
| forms | one kernel body; two sources (`None`: `x` holds the values; `"swiglu"`: `x` holds the gate and up halves, width 17408 only); three launch arms (plain, wait, wait + release) |
| dtypes | bf16 `x` (bf16 gate and up values under the gate / up source); one fp32 `scale`; packed E2M1 `codes` (uint8); E4M3 `scales`; fp32 arithmetic |
| layouts | contiguous slabs; 16-byte aligned operands (`scale`: 4-byte); no written operand overlapping another |
| determinism | bitwise replay and batch invariance (the [status page](/operations/determinism)) |
| DSL | nvidia-cutlass-dsl >= 4.8.0. The default source: on cc 10.0 / 10.3 both compiler flavours of the DSL (CUDA 12.9 and CUDA 13.4) assemble the kernel and are served; on cc 10.0 both ran under CuTe DSL 4.8.0 and 4.8.1 and wrote the same bytes at width 5120. On cc 10.7 the compiler must be CUDA 13.4 or later (the CUDA 12.9 flavour rejects the `sm_107a` target and is declined by name before JIT). The gate / up source: served under a compiler of CUDA 13.4 or later on every part of its list (cc 10.0 and cc 10.7) -- the compiler its device tests ran with; under an older compiler, the CUDA 12.9 flavour among them, the source is declined by name before JIT, and on cc 10.0 the default source is served there as before. Other DSL versions are served unverified |

Tests: `test/python/row_quantize/frost/test_row_quantize_fp4_decode.py` (host declines, the config's limits and tables, the
rendering pinned per target with the byte every global load and store addresses and the compiled kernel's operand wiring, and
tied to the entry's own launch arguments, the scale positions against the layout a block-scaled FP4 multiply reads, the
launch facts against the configuration arithmetic and against the profiler's record of a launch, the device cells against
the references above under eleven global scales, the scale byte of every finite bf16 block maximum, the exact cells, the
equality with the NVFP4 form of the add + RMSNorm + quantize step, at width 17408 the accept / reject pair of each compute
capability, the reference at 1 .. 8192 rows, the seam between a row's two thread blocks and the equality with the gate / up
entry on exact rounding ties, blocks with a NaN or an infinity, output ownership, the
bit-neutral arms, the wait behind a predecessor that released early, the release beside a dependent launch, CUDA-graph
replay, a launch behind the pending initialization of every entry-owned pair it writes -- the pair by default and passed
back whole, as one of the two or as a view, slices of another row count's pair; eager in both directions, from two streams, in
a raw capture and in the `torch.cuda.graph` flow, for two row counts and on a recycled block; for the gate / up source its
typed declines, the shape of `x`, the overlap rule over both halves of `x`, the accept / reject pair of its capability list,
the rendering -- four loads and the byte each addresses, the SiLU and the one rounding per element, which load reaches which
operand -- the reference of the values at 1 .. 8192 rows, the exact rows against the default source by raw bytes, blocks
with a value that is not finite, the bit-neutral arms and the profiler's record) and
`test_row_quantize_fp4_decode_determinism.py` (replay, batch invariance and locality at both widths and under the gate / up
source; goldens at width 5120). Source:
`python/cudnn/row_quantize/frost/`.
