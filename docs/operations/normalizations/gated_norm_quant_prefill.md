# Gated RMSNorm + Quantize Prefill Step (SM100-class)

**Experimental.** `cudnn.GatedNormQuantPrefill` (also `cudnn.norm.frost.GatedNormQuantPrefill`) is the gated norm of a
linear-attention layer -- the RMSNorm of the attention output per head of 128 under the norm weight, times `SiLU(z)`
-- with the static FP8 quantization of the layer output, at prompt row counts, as ONE CuTe DSL launch:

```text
ss       = sum_i o[i]^2                                              per head of 128: one fixed balanced tree
inv      = rsqrt( ss / 128 + eps )
out[i]   = bf16( ((o[i] * inv) * weight[i]) * (z[i] / (1 + exp(-z[i]))) )   fp32 arithmetic, ONE rounding to bf16
codes[i] = e4m3( out[i] * (1 / scale) )                              saturating at +-448
```

`o` and `z` are bf16 `[rows, 48, 128]` or `[rows, 6144]` with `rows` in 1 .. 16384 (a runtime argument). `weight` is
the norm weight as stored, bf16 `[128]`: the kernel applies `weight`, not `1 + weight`. `scale` is one fp32 element.
`codes` is `float8_e4m3fn`, `out` is bf16, each with the row shape of `o`; a consumer reads `code * scale`. Compute
capability 10.x; a CuTe DSL >= 4.8.0.

It is the prompt-pass counterpart of the tail of the fused decode step: **given the same `o`, `z`, `weight`, `scale`
and `eps`, `out` and `codes` are the bytes `cudnn.GdnDecodeFused` writes as `out` and `qout` for a request**, so a
row of a prompt and a decode row of the same sequence agree bit for bit. It is a class of its own, not a form of
another entry:

- [`cudnn.AddNormQuantDecode`](/operations/Normalizations/add_norm_quant_decode) normalizes a whole row of 5120 with
  one sum tree over the row and applies `1 + weight`. This entry normalizes each head of 128 with that head's tree,
  applies `weight`, and multiplies by the gate in front of the one rounding to bf16: another operand set, another
  tree, another rounding chain.
- [`cudnn.ops.gated_rmsnorm_forward`](/operations/gated_rmsnorm) is the gated RMSNorm without a
  quantization and with its own sum order. Its bytes are not this entry's; this entry has no form without codes and
  names that function when one is asked for.

Two forms, chosen at construction by the required keyword `bf16`: `bf16=False` writes `codes`; `bf16=True` writes
`out` and the same `codes`. The required keyword `quant` names the quantization; `"e4m3_static"` is the one served
word.

## Numerics contract

The sum tree and the rounding chain are the contract, not a tolerance. Per row and per head, in fp32 on the bf16
operands:

1. The sum of squares of a head is ONE fixed tree of 128 leaves in element order. Each square is one explicitly
   rounded fp32 product (never fused into an addition). A thread owns eight consecutive elements and sums its eight
   squares as a balanced tree; the sixteen lanes that own the head are summed by a butterfly with offsets 1, 2, 4, 8.
2. `inv = rsqrt( ss / 128 + eps )`: the mean and `eps` in one fused step, then the part's approximate reciprocal
   square root (`rsqrt.approx.f32`).
3. `y = ((o * inv) * weight) * (z / (1 + exp(-z)))`: three multiplications in that order; the gate is one approximate
   exponential, one addition and one correctly rounded division.
4. `out = bf16(y)`: ONE rounding, nearest-even. This bf16 value is the value of record: the codes are formed from it.
5. `codes = e4m3( fp32(out) * div.rn(1, scale) )`: one correctly rounded reciprocal of the scale per thread (the same
   value in every thread of a launch), one multiplication per element, and the nearest-even conversion that saturates
   at +-448 (codes `0x7E` / `0xFE`).

The suite compares every byte of `out` and of `codes` with the fused decode step on the same device -- at the row
counts where that step runs each of its thread-block policies, at two values of `eps`, and for every finite bf16 value
of `z` -- and every code byte with step 5 evaluated on the host from the launch's own `out`. Rows whose `out` is
decided on the host by construction (heads of `+-1`, a gate of exactly 32, the weight placing `out` on chosen values)
are compared byte for byte with literal codes: exact codes, the saturation, ties to the even code, signed zeros;
the same rows are decided at head magnitudes from `2^-56` to `2^60` and, at the smallest `eps` the entry accepts, for
a head of zeros, a head whose squares underflow and a head whose mean of squares is subnormal.

What each comparison holds. The association of a head's sum is held exactly, without the decode step: three
constructed heads are signed zeros or keep their values according to the order of the additions inside a thread and
across the lanes. The comparison with the decode step runs on drawn operands (more than three million elements, and
the rows of one decode launch tiled to 1024, 2051 and 16384 rows): it holds the last bits of the product chain, of
the root and of the gate over that sample, not by construction.

What changes bytes: the operand values and `eps`; `scale` moves codes only. What never changes a byte: the row count,
a row's position, the other rows and the other heads of the row, the row stride of `o` or `z`, and `bf16` (the codes
of the two forms are equal). A row alone writes the bytes it writes inside a call of up to 16384 rows.

A head of `o` that holds a NaN or an infinity is outside the arithmetic: a NaN makes every `out` of its head NaN; an
infinity alone leaves a NaN at its own element and signed zeros at the head's other elements (the reciprocal root of
an infinite sum is zero); the code of a NaN is unspecified. Every other head and row is unaffected. A non-finite `z`
affects its own element alone. A head whose squares underflow normalizes against `eps`; a head whose sum of squares
overflows fp32 writes signed zeros. `scale` is by contract a finite positive value in `2^-100 .. 2^100`; it is not
read on the host.

`eps` is any Python `float` or `int` whose fp32 value is finite and positive. From `2^-101` (about `3.9e-31`) up, the
mean and `eps` as one fused step and as a product followed by an addition are the same fp32 value for every sum of
squares. Below it the two can differ in the last bit on a head whose sum of squares is under `2^-119`; equal bytes
with the decode step then rest on both kernels being lowered alike, which no test holds.

The bytes follow the part's `rsqrt.approx` and `ex2.approx` units. Equal bytes across GPU architectures are not part
of the contract (see [determinism](/operations/determinism)).

## Usage

```python
import torch
import cudnn

dev = torch.device("cuda", 0)
norm = cudnn.GatedNormQuantPrefill(dev, 48, 1e-6, bf16=True, quant="e4m3_static")   # one entry per form
norm.compile()                                        # plan time: typed declines, DSL gates, the one compile
codes = torch.empty(rows, 48, 128, dtype=torch.float8_e4m3fn, device=dev)
out = torch.empty(rows, 48, 128, dtype=torch.bfloat16, device=dev)
out, codes = norm(o, z, weight, scale, codes, out)    # the caller's tensors, as given

codes_only = cudnn.GatedNormQuantPrefill(dev, 48, 1e-6, bf16=False, quant="e4m3_static")
_, codes = codes_only(o, z, weight, scale, codes)     # the same code bytes; out is not written
```

One compiled kernel serves every row count: all tensors are launch arguments (addresses and the two row strides) and
`rows` is a runtime argument, so no shape enters the compiled kernel, the compile key is the config alone, and a
captured CUDA graph holds pointers, never values. `compile()` needs no operand and allocates nothing. The launch goes
to torch's current stream of the entry's device. That device need not be the caller's current one: the compile and the
launch run under the entry's device, and the caller's current device is restored afterwards. A prompt longer than
16384 rows is several calls. There is no workspace; a warm call allocates nothing and reads no device memory to the
host.

| operand | dtype | shape | notes |
| --- | --- | --- | --- |
| `o` | bf16 | `[rows, 48, 128]` or `[rows, 6144]`, rows 1 .. 16384 | read only; the attention output |
| `z` | bf16 | the row count of `o`, either row shape | read only; the gate operand; may be the same tensor as `o` |
| `weight` | bf16 | `[128]` | the norm weight as stored, one value per column of a head |
| `scale` | fp32 | one element (0-d or `[1]`) | the static scale; read on the device only |
| `codes` | `float8_e4m3fn` | `[>= rows, 48, 128]` or `[>= rows, 6144]` | required; rows past the call's are not written |
| `out` | bf16 | `[>= rows, 48, 128]` or `[>= rows, 6144]` | required with `bf16=True`, declined with `bf16=False` |

Each row of `o` and of `z` is contiguous, and with more than one row their row stride is a multiple of 8 elements and
at least 6144, so the rows of a wider slab bind as they are (for example `slab[:, 10240:]` of a `[rows, 16384]`
projection output, or one kept token of a `[rows, tokens, 6144]` tensor). `weight`, `codes` and `out` are contiguous.
`o`, `z`, `weight` and `out` start at a 16-byte aligned address, `codes` at an 8-byte and `scale` at a 4-byte aligned
one. Every operand lives on the entry's device, and no written operand may overlap another operand.

**The entry owns no output.** `codes` and `out` are the caller's buffers and are returned as given; the entry
allocates nothing at any time. A caller may pass a buffer that another entry owns: the launch is ordered behind the
pending stream work of every entry-owned allocation of the device that it writes (through `cudnn.frost.init_order`;
rule 16 of `python/cudnn/frost/README.md`), on whatever stream it runs, without a host wait in eager execution.

Everything the entry does not serve is declined by name: `TypeError` for a non-tensor, a dtype, a `heads` that is not
an `int`, a `bf16` that is not a `bool`, or a `rows` of `compile` that is not an `int`; `ValueError` for a head count
outside the kernel's structure (an even number in 2 .. 64), an `eps` that is not a finite positive Python `float` or
`int`, a `quant` outside the vocabulary, a missing `codes`, a missing or surplus `out`, a shape, a row stride, an
alignment, a device mismatch, an overlap, an empty call, or a row count asked of a launch fact that is not an `int`;
`NotImplementedError` for a structurally valid head count other than 48, `quant` of `"nvfp4"`, `"e4m3_row"` or `None`,
a row count above 16384, a non-contiguous operand, an operand whose lazy negative bit is set (`Tensor.is_neg()`: its
values are the negation of the bytes the kernel reads and writes), a device that is not CUDA, a compute capability
outside 10.x, and the CuTe DSL gates (not installed, below 4.8.0, without the part's target, or with a compiler that
cannot assemble it). The operand checks import no DSL module and run before every compile and every launch; the
architecture gate and the DSL gates run in `compile()`, before the kernel module is imported.

## Launch facts

The entry states what a row count launches without launching it: three read-only answers, with `cfg_for`'s argument.

| fact | answer |
| --- | --- |
| `kernel_symbols_for(rows)` | the symbol of the entry's compiled kernel as a one-element tuple; empty until the entry is compiled. One compiled kernel serves every row count. The symbol carries the form directly behind the kernel's name -- `cudnn_kernel_cutlass_frost_gated_norm_quant_prefill_h48x128_bf16_e4m3_static_eps358637bd_...` for the form with `out` at `eps = 1e-6` -- so two forms never share a symbol |
| `form_for(rows)` | the form as plain data: the four fields of the entry's config (`HEADS`, `EPS`, `BF16_OUT`, `QUANT`). The compile key is the config alone. A fresh `dict` on every call |
| `launch_shape_for(rows)` | `(grid, block, shared_memory)`: one thread block per row, 16 threads per head, no shared memory -- `((3, 1, 1), (768, 1, 1), 0)` for three rows |

A row count outside 1 .. 16384 is a typed decline (`ValueError` for one that is not a positive `int`,
`NotImplementedError` past 16384), and none of the three compiles, launches or touches device memory.

The kernel holds no thread-block barrier, no mbarrier, no shared-memory buffer and no dependent-launch control: a
head's sum crosses its sixteen lanes by warp shuffles, and every thread loads and stores its own eight elements.

## Support matrix

| question | answer |
| --- | --- |
| device | compute capability 10.x; 9.0 and 12.x are declined by type. The kernel's rendering is checked for the `sm_100a`, `sm_103a` and `sm_107a` targets. Which parts the suite has run on is the entry's row of the [status page](/operations/determinism) |
| rows | 1 .. 16384 per call (runtime argument); 16385 and up declined by name |
| heads | 48 heads of 128 (6144 elements per row), fixed at construction; another even count up to 64 is declined by name. The head width 128 is not an argument (the tree and the divisor are those of 128) |
| forms | two: `codes`; `out` and `codes` |
| dtypes | bf16 `o` / `z` / `weight` / `out`; E4M3 `codes`; one fp32 `scale`; fp32 arithmetic, rounded once to bf16 in front of the quantization |
| layouts | `o` and `z` rows of a wider slab (row stride a multiple of 8 elements, at least 6144) or contiguous; everything else contiguous; 16-byte aligned `o` / `z` / `weight` / `out`, 8-byte `codes`, 4-byte `scale`; no written operand overlapping another |
| determinism | bitwise replay and batch invariance by construction; the verified parts are on the [status page](/operations/determinism) |
| DSL | nvidia-cutlass-dsl >= 4.8.0. On cc 10.7 the compiler must be CUDA 13.4 or later (the CUDA 12.9 flavour rejects the `sm_107a` target): declined by name before JIT otherwise. A DSL build that reports no compiler version is not declined by this gate |

Tests: `test/python/norm/frost/test_gated_norm_quant_prefill.py` (host declines, the config's limits and its two empty
tables, the rendering's properties per target, the launch facts against the configuration arithmetic and against the
profiler's record of a launch, every byte against the fused decode step, the codes against the static rule, rows
decided by construction, the association of a head's sum on constructed heads, non-finite values, rows of wider
slabs, output ownership, one compile for every row count,
CUDA-graph replay, the warm path) and `test_gated_norm_quant_prefill_determinism.py` (replay, batch invariance,
locality, the row ceiling, goldens). Source: `python/cudnn/norm/frost/`.
