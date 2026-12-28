# FP8 Projection for Decode Rows (SM100-class)

**Experimental.** `cudnn.Fp8ProjectionDecode` (also `cudnn.gemm.Fp8ProjectionDecode`) is a dense projection of FP8 E4M3
activations by an FP8 E4M3 weight at decode-time row counts, as ONE CuTe DSL launch:

```text
out[t, n] = bf16(scale * sum_k activation[t, k] * weight[n, k])

weight      [OUT_FEATURES, IN_FEATURES]  torch.float8_e4m3fn, row-major
activation  [rows, IN_FEATURES]          torch.float8_e4m3fn, rows 1 .. 8,192
scale       one element                  torch.float32 (the caller's product of the activation scale and the weight scale)
out         [rows, OUT_FEATURES]         torch.bfloat16, caller-owned
```

The sum is accumulated in fp32 on the tensor core (`tcgen05` FP8 MMA), scaled once and cast once to bf16 (round to
nearest even; no saturation -- a value past the bf16 range is an infinity of its sign). The K axis is cut into `split_k`
slices, one CTA of a cluster each; a slice is one accumulation chain over its 128-element K tiles in ascending K, and the
slice sums are added in slice order through DSMEM (`st.async`) on the cluster's first CTA. At `split_k=1` a CTA walks
the whole K axis as one chain: there is no cluster and no reduction. Under dependent launch the weight stream is issued
BEFORE the kernel waits for its predecessor, so the weight bytes are already moving while the kernel that produces
`activation` still runs.

**Two scale forms**, fixed at construction (`scale_form`). `"per_tensor"` (the default) is the form above: `scale` is
one fp32 element. `"per_channel_row"` takes one scale per weight row and one per activation row, both read on the
device:

```text
out[t, n] = bf16((sum_k activation[t, k] * weight[n, k]) * (weight_scale[n] * activation_scale[t]))

scale             the pair (weight_scale, activation_scale)
weight_scale      [OUT_FEATURES] or [OUT_FEATURES, 1]   torch.float32, one per weight row
activation_scale  [rows], or [R, 1] with R >= rows      torch.float32, one per activation row (the first rows are read)
```

The kernel forms the scale product first -- `fp32(weight_scale[n] * activation_scale[t])`, one fp32 multiply -- then
multiplies the sum by it and casts once. A row quantiser's own scale buffer (`[R, 1]` with `R` at least the rows) binds
as it is: the host takes a view of its first `rows` elements, without a copy.

It is a direct-call step entry, the same kind as the fused GDN decode step and the shared-expert decode pair: an inference
step with no backward, called by an engine that owns the tensors. It is not a graph node and it does not touch the GEMM
engine.

## Usage

```python
import torch
import cudnn
from cudnn.gemm import ProjectionGeometry

dev = torch.device("cuda", 0)
entry = cudnn.Fp8ProjectionDecode(dev, ProjectionGeometry(4608, 8192))    # split_k = 4 by the geometry rule
entry.compile(rows)                                                       # plan time; entry.compile() compiles every rendering
out = entry(weight, activation, scale, out)                               # launches on torch's current stream of dev

# another split is another byte class and another entry:
entry_split2 = cudnn.Fp8ProjectionDecode(dev, ProjectionGeometry(4608, 8192), split_k=2)

# a geometry whose default split is not a served class is built with an explicit split (the default declines by name):
entry_wide = cudnn.Fp8ProjectionDecode(dev, ProjectionGeometry(16384, 5120), split_k=1)

# a given form is taken as given -- it states the late tensor-memory release if it wants the pick's order there:
from cudnn.gemm import ProjectionForm
entry_given = cudnn.Fp8ProjectionDecode(
    dev, ProjectionGeometry(16384, 5120), split_k=1, form=ProjectionForm(MMA_M=128, STAGES=8, HOLD_TMEM=True)
)

# the per-channel-row scale form: one scale per weight row and one per activation row; another byte class, another entry
entry_rows = cudnn.Fp8ProjectionDecode(dev, ProjectionGeometry(5120, 10240), split_k=2, scale_form="per_channel_row")
out = entry_rows(weight, activation, (weight_scale, activation_scale), out)
```

Nothing is captured at construction: the tensors are launch arguments, so one entry serves every layer of its
geometry. Every launch re-runs the binding checks (type, dtype, device, shape, contiguity, alignment) before the compiled
kernel is looked up; the host path makes views only -- no conversion, no copy, no device allocation, no device read.
`out` must not overlap `weight`, `activation` or the per-tensor `scale` (not checked). The two operands of the
per-channel-row form ARE checked before every launch: `weight_scale` (its `OUT_FEATURES` elements) and
`activation_scale` (its first `rows` elements, what the kernel reads) may not share a byte with `out` -- a `ValueError`
that names the operand. `activation_scale` is typically another kernel's output carved from a caller's buffer, and the
result of an overlap would depend on the order thread blocks run in; the elements of a longer buffer past `rows` may
lie anywhere.

`out` can be a buffer another direct-call entry of the device allocated for itself and recorded with
`cudnn.frost.init_order` (for example an output of `cudnn.AddNormQuantDecode`; rule 16 of `python/cudnn/frost/README.md`
lists the entries that record and those that do not yet), whose initialization is still queued on the stream that
allocated it. The entry allocates nothing, but its launch is ordered behind every such pending initialization of the bytes
it writes, on whatever stream it runs: the launch stream waits for an event recorded behind the allocation, without a host
wait and without synchronizing a stream or the device; under a stream capture the call waits for that one event on the
host before its captured launch. The operands the launch only reads stay the caller's to order.

**The row count is a compile key up to 32 rows.** There the kernel is specialised on `rows` (its output bounds and its
token tile are trace-time constants), so an entry holds one rendering per row count 1 .. 32, each a fraction of a second
to compile. This is a stated, bounded exception to the rule that a runtime extent is not a compile key; `GdnDecodeFused`
keys on its row count the same way. `compile(rows)` is the plan-time site -- after it a launch at that row count is a
cache hit that compiles nothing. A launch at a row count that was never compiled compiles it on first use; a serving
path should not rely on that. `entry.cfg_for(rows)` returns the rendering of a row count and `entry.key(rows)` its
compile key.

**More than 32 rows run a grid of token tiles.** A call of 33 .. 8,192 rows is still one launch. Its grid is
`(OUT_FEATURES / weight tile, split_k x ceil(rows / 32), 1)`: one more row of thread blocks (of clusters, at a split
above one) per 32 rows, and every thread block computes one 32-row token tile exactly as in a call of 32 rows. One
further rendering per entry serves all of these row counts. Its output-row and `activation_scale` extents are read at
launch, so above 32 rows the row count is not a compile key: `compile(33)` covers every one of them, and an entry holds
at most 33 renderings. The token grid takes the class's form of 32 rows as written -- the same weight tile and ring
depth; a pick that lowers the ring to fit one wave does not apply -- and always releases the tensor memory late,
because a token grid can take more than one wave. By the slot count (SMs times CTAs per SM -- a model, not a placement
measurement) every token grid does on 148, 152 and 212 SMs, with one exception: `ProjectionGeometry(4608, 8192)` at
split 2 with 33 .. 64 rows launches `(72, 4, 1)`, 288 thread blocks at two per SM, which still fit one wave on all
three. That grid releases late as well: the late release is one conservative order for every token grid, not a measured
choice. It is a functional form: nothing above 32 rows was measured with this
entry and no performance claim is made for it. 8,192 rows is the largest row count the tests run, not a limit of the
kernel; a larger one is declined by name.

## Numerics contract

The output bytes are a function of `(geometry, split_k, scale_form)` on one runtime, and of nothing else:

- `split_k` changes the fp32 association (the number of slice sums and adds), so it is a NUMERICS attribute. It is fixed
  at construction -- given, or `split_k_for(geometry)`, a function of the geometry alone (4 at
  `ProjectionGeometry(4608, 8192)`, 2 at `ProjectionGeometry(8192, 2048)`, 4 at every other served geometry) --
  and never depends on the row count or on the part. The entry never switches the split by itself. The default is not
  a served class at every geometry: `ProjectionGeometry(16384, 5120)` and `ProjectionGeometry(14336, 5120)` are served
  at split 1 only, so their entries are built with an explicit `split_k=1`, and the decline of the default says so.
  Four of the five per-channel-row classes are built with an explicit split in the same way (the second table below).
- `scale_form` says what `scale` is. The per-channel-row form has one more fp32 rounding than the per-tensor form (the
  scale product), so it is a NUMERICS attribute too: fixed at construction, and a geometry and split served in both
  forms are two byte classes. Its chain per output element: the fp32 sum `s` as above;
  `m = fp32(weight_scale[n] * activation_scale[t])`; `p = fp32(s * m)`; `out = bf16(p)`, round to nearest even, no
  saturation. The association `s * (ws * xs)` is fixed -- `(s * ws) * xs` is another fp32 value on some elements -- and
  no multiply feeds an add, so nothing is contracted.
- Everything else is a performance form (`cudnn.gemm.ProjectionForm`): the weight rows per CTA (`MMA_M`), the depth of
  the operand ring (`STAGES`), the tensor-memory columns a CTA allocates (`TMEM_COLS`), the token tile (`TOKEN_TILE`),
  whether the weight stream runs ahead of the dependent-launch wait (`PREWAIT_WEIGHTS`) and when the epilogue releases
  the tensor memory (`HOLD_TMEM`). No field of a form enters a sum. Without `form=` the entry takes its pick per row
  count on the part's own readings (the two sections below); `form=ProjectionForm(...)` overrides the pick as a whole
  for every row count and cannot name a split.
- A row's bytes are the same alone and among up to 8,192 rows, at any position, with any neighbours (batch invariance), and
  identical across repeated launches. See [determinism](/operations/determinism).

Served byte classes of the per-tensor form -- every other `(geometry, split_k, scale_form)` is declined by name:

| geometry | `split_k` | note |
| --- | --- | --- |
| `ProjectionGeometry(4608, 8192)` | 4 | the default of the geometry |
| `ProjectionGeometry(4608, 8192)` | 2 | explicit `split_k=2`; another byte class than split 4 |
| `ProjectionGeometry(8192, 2048)` | 2 | the default of the geometry |
| `ProjectionGeometry(5120, 6144)` | 4 | the default of the geometry |
| `ProjectionGeometry(5120, 6144)` | 2 | explicit `split_k=2`; another byte class than split 4 |
| `ProjectionGeometry(16384, 5120)` | 1 | explicit `split_k=1` (one K slice per weight tile, no cluster reduction); the geometry's default split, 4, is not served |
| `ProjectionGeometry(14336, 5120)` | 1 | explicit `split_k=1`; the geometry's default split, 4, is not served |

Served byte classes of the per-channel-row form (`scale_form="per_channel_row"`):

| geometry | `split_k` | note |
| --- | --- | --- |
| `ProjectionGeometry(5120, 10240)` | 2 | explicit `split_k=2`; the geometry's default split, 4, is not served; the geometry is not served in the per-tensor form |
| `ProjectionGeometry(14336, 5120)` | 1 | explicit `split_k=1`; another byte class than the per-tensor class of this geometry and split |
| `ProjectionGeometry(5120, 6144)` | 2 | explicit `split_k=2`; another byte class than the per-tensor class of this geometry and split; split 4 is not served in this form |
| `ProjectionGeometry(34816, 5120)` | 4 | the default of the geometry; the geometry is not served in the per-tensor form |
| `ProjectionGeometry(5120, 17408)` | 2 | explicit `split_k=2`; the geometry's default split, 4, is not served; the geometry is not served in the per-tensor form |

A decline names what IS served: the geometries served in the given form when no form serves the given one, the scale
forms a geometry is served in when the given form is not among them, else the splits served at that geometry in that
form. A decline of a per-tensor call names per-tensor classes only.

On the validated cc 10.3 part, split 2 measured faster than split 4 at 17 .. 32 rows of
`ProjectionGeometry(4608, 8192)`. The entry still never changes the split with the row count: a caller that wants
split 2 in that band builds a second entry and owns the statement that the two bands are different byte classes; one
entry is batch-invariant over every row count it serves. `ProjectionGeometry(5120, 6144)` is served at split 4 and at
split 2 in the same way: two entries, two byte classes, each batch-invariant over every row count it serves.

Against an fp64 reference of the E4M3 operands every finite element satisfies
`|out - ref| <= half a bf16 ulp + |scale| * sum_k |activation| |weight| * (IN_FEATURES + split_k + 1) * 2^-23`; operands
whose partial sums are exact in fp32 (small integers, subnormal codes, the largest code with equal or alternating signs)
give the host's bytes. A NaN code in one activation row makes that output row NaN and leaves the other rows' bytes
untouched; a NaN code in a weight row makes that output column NaN.

In the per-channel-row form the bound has one more rounding and the per-element scale product in the place of
`|scale|`, with `ws = weight_scale[n]` and `xs = activation_scale[t]`:
`|out - ref| <= half a bf16 ulp + |ws * xs| * sum_k |activation| |weight| * (IN_FEATURES + split_k + 2) * 2^-23`.
It is stated for normal-range products only: both scales finite; the fp32 scale product and the scaled sum each either
zero because a factor is zero, or at least `2^-126` in magnitude and finite; the reference inside the bf16 range.
Outside that domain the bound says nothing -- a subnormal product has an absolute rounding error, not a relative one,
and an infinite one has none -- and the contract is the chain itself: operands whose partial sums are exact in fp32 give
`bf16(fp32(S * fp32(ws * xs)))`, computed on the host in that order, for arbitrary scales. That covers a zero scale (the
zero written carries the sign of the product; a NaN where the other scale is an infinity), a subnormal scale product, a
product past the bf16 range (an infinity of its sign, no saturation) and an infinite scale product (a NaN where the sum
is zero). With constant scale vectors `w0` and `x0` the form writes the bytes of the per-tensor entry called with
`fp32(w0 * x0)` at the two classes served in both forms; one `activation_scale` element moves its output row only, one
`weight_scale` element its output column only.

## The measured pick

The pick reads the row count and the part (SM count, shared memory per SM, per-CTA opt-in) and returns a form. The token
tile is the smallest of 8 / 16 / 32 that holds the rows and a CTA allocates the 32 tensor-memory columns that tile needs,
at every served class. More than 32 rows are a grid of 32-row token tiles in the form of 32 rows as written, with the
late tensor-memory release; that is not a measured pick, and the tables below end at 32 rows. At `ProjectionGeometry(4608, 8192)` (either split) and `ProjectionGeometry(8192, 2048)` the ring
depth comes from a table measured on a cc 10.3 part (152 SMs); it is lowered until the grid fits one wave on the part.
On the cc 10.3 readings:

| class | rows | weight tile, stages, token tile | shared memory per CTA | CTAs | CTAs per SM |
| --- | --- | --- | ---: | ---: | ---: |
| `(4608, 8192)`, split 4 | 1 .. 4 | 64, 11, 8 | 107,904 B | 288 | 2 |
| `(4608, 8192)`, split 4 | 5 .. 8 | 64, 7, 8 | 71,040 B | 288 | 3 |
| `(4608, 8192)`, split 4 | 9 .. 16 | 64, 7, 16 | 84,352 B | 288 | 2 |
| `(4608, 8192)`, split 4 | 17 .. 32 | 64, 7, 32 | 110,976 B | 288 | 2 |
| `(4608, 8192)`, split 2 | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 8, 8 / 16 / 32 | 76,160 / 86,400 / 106,880 B | 144 | 3 / 2 / 2 |
| `(8192, 2048)`, split 2 | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 8, 8 / 16 / 32 | 76,160 / 86,400 / 106,880 B | 256 | 3 / 2 / 2 |

"CTAs per SM" is what shared memory lets the launcher place; with 32 columns each, every placed CTA also gets its
tensor memory (an SM has 512 columns). The entry validates that ledger: a form whose placed CTAs would ask for more than
512 columns is declined by name, because a CTA without columns would park inside its allocation. That the same forms
stay one wave on 148 and 212 SMs is a slot-count model (SMs times CTAs per SM), pinned by a host test; it is not a
placement measurement. Other ring depths, the 128-row weight tile, 64 / 128 columns, a wider token tile and the knobs
below are reachable through `form=` where the ledger admits them, and every one of them writes the default's bytes.

## The classes run as written -- not measured with this entry

At `ProjectionGeometry(5120, 6144)` (either split), `ProjectionGeometry(16384, 5120)` and
`ProjectionGeometry(14336, 5120)`, and at every class of the per-channel-row form, the pick is one table row per class,
run as written on every part: it does not follow
the SM count, and the ring is lowered only until a CTA fits the part's per-CTA shared-memory limit. **No row of this
table was measured with this entry**; the rows are admitted for their bytes and carry no performance claim. On the
readings of the table above:

| class | rows | weight tile, stages, token tile | shared memory per CTA | CTAs | CTAs per SM |
| --- | --- | --- | ---: | ---: | ---: |
| `(5120, 6144)`, split 4 | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 7, 8 / 16 / 32 | 71,040 / 84,352 / 110,976 B | 320 | 3 / 2 / 2 |
| `(5120, 6144)`, split 2 | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 11, 8 / 16 / 32 | 103,808 / 117,120 / 143,744 B | 160 | 2 / 1 / 1 |
| `(16384, 5120)`, split 1 | 1 .. 8 / 9 .. 16 / 17 .. 32 | 128, 8, 8 / 16 / 32 | 139,520 / 147,712 / 164,096 B | 128 | 1 |
| `(14336, 5120)`, split 1 | 1 .. 8 / 9 .. 16 / 17 .. 32 | 128, 8, 8 / 16 / 32 | 139,520 / 147,712 / 164,096 B | 112 | 1 |
| `(5120, 10240)`, split 2, per-channel-row | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 11, 8 / 16 / 32 | 103,808 / 117,120 / 143,744 B | 160 | 2 / 1 / 1 |
| `(14336, 5120)`, split 1, per-channel-row | 1 .. 8 / 9 .. 16 / 17 .. 32 | 128, 8, 8 / 16 / 32 | 139,520 / 147,712 / 164,096 B | 112 | 1 |
| `(5120, 6144)`, split 2, per-channel-row | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 11, 8 / 16 / 32 | 103,808 / 117,120 / 143,744 B | 160 | 2 / 1 / 1 |
| `(34816, 5120)`, split 4, per-channel-row | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 7, 8 / 16 / 32 | 71,040 / 84,352 / 110,976 B | 2,176 | 3 / 2 / 2 |
| `(5120, 17408)`, split 2, per-channel-row | 1 .. 8 / 9 .. 16 / 17 .. 32 | 64, 11, 8 / 16 / 32 | 103,808 / 117,120 / 143,744 B | 160 | 2 / 1 / 1 |

These grids are not held to one wave. By the slot count (SMs times CTAs per SM -- the same model as above, not a
placement measurement) `(5120, 6144)` takes two waves from 9 rows on 148 and on 152 SMs at either split (320 CTAs at two
per SM, 160 at one per SM) and one wave on 212 SMs; the three split-2 classes of the per-channel-row form (160 CTAs)
do the same; `(34816, 5120)` at split 4 (2,176 CTAs) takes 5 / 5 / 4 waves on 148 / 152 / 212 SMs at 1 .. 8 rows and
8 / 8 / 6 from 9 rows; every other row of the table fits one wave on all three. A grid of
more than one wave is admitted without a performance claim. The ledger of the previous section holds at every row (at
most 96 columns per SM), and the other forms are reachable through `form=` in the same way -- with one exception in the
per-channel-row form: a class with more than one K slice takes the 64-row weight tile only, and
`ProjectionForm(MMA_M=128, ...)` is declined there by name, a `ValueError` at construction. An epilogue thread reads a
128-row tile in two accumulator loads, and a slice that ships its sums would issue its first remote store while the
second load is still unread; the form ships one order only, in which every accumulator load of a thread has been read
from before the thread's first store that completes bytes on a barrier. The split-1 class
(`ProjectionGeometry(14336, 5120)`) has no remote store and takes both tiles.

## The tensor-memory release (`HOLD_TMEM`)

`HOLD_TMEM` off: the epilogue releases the tensor memory right after its accumulator read; on: it holds the columns
until every register read from them is consumed, which moves the deallocation behind the output store. Both orders write
the same bytes.

- At `ProjectionGeometry(4608, 8192)` and `ProjectionGeometry(8192, 2048)` the pick leaves it off: measured on a
  cc 10.3 part the held form is the slower one, so it stays an opt-in there.
- At every class run as written the pick sets it. Their grids can take more than one wave, so the columns one CTA
  deallocates can be allocated by another CTA of the same launch; with the late release a CTA's registers are consumed
  (the remote stores of a slice sum, the output store) before its columns are released -- the order the tensor-memory
  paragraph of Rule 11 in `python/cudnn/AGENTS.md` asks for. The two orders were not timed against each other at these
  classes; the tests compare their bytes at every row count.
- A given `form=` is taken as given at every per-tensor class in a call of one token tile (1 .. 32 rows):
  `ProjectionForm(MMA_M=128, STAGES=8)` releases early, and `ProjectionForm(MMA_M=128, STAGES=8, HOLD_TMEM=True)` is the
  rendering the pick of a split-1 class compiles. `HOLD_TMEM` has to be a `bool`: any other value (a string, `None`, an
  integer) is declined at construction, a `ValueError`, whatever row counts the entry is then called with.
- More than 32 rows release late in every class: the token grid takes the weight tile and the ring depth of the pick or
  of a given `form=`, and replaces a `HOLD_TMEM` of either value by the late release. A token grid can take more than
  one wave, and the same order is kept for the one grid that the slot count still places in one wave (see "More than
  32 rows run a grid of token tiles" above): a conservative policy, not a measured choice -- the early release is not
  a rendering of the token grid.
- The per-channel-row form ships the late release ONLY. Its epilogue reads the two scale vectors between the accumulator
  read and the output store, and the early order was not validated with it: a `form=` whose `HOLD_TMEM` is off (the
  default of `ProjectionForm`) is declined there by name, a `ValueError` at construction. A caller's own form in that
  scale form says `ProjectionForm(..., HOLD_TMEM=True)`.

## Dependent launch

`pdl=True` (default off) puts the programmatic-stream-serialization attribute on every launch. The kernel then waits for
its predecessor right before it reads `activation`; the barrier inits, the tensor-memory allocation and the first weight
K tiles run ahead of that wait. **Caller obligation:** no kernel that can still be in flight when the launch starts
writes `weight` or `scale` (static weights and a static scale satisfy it).

In the per-channel-row form `activation_scale` can be a predecessor's output like `activation` (a row quantiser writes
both): under `pdl` the epilogue threads issue a wait of their own right before they read the scale vectors. **Caller
obligation in that form:** no kernel that can still be in flight when the launch starts writes `weight` or
`weight_scale`. `weight_scale` is held to the rule of `weight` on purpose: it is a layer constant, and where the kernel
reads it is not part of the contract.

`pdl_release` (default: follows `pdl`, as `GdnDecodeFused` does) releases the successor after the kernel's last weight
issue. That creates an obligation for the consumer: a kernel launched behind this one WITH the attribute may start while
this one runs, must issue its own wait before it reads `out`, and -- if it allocates tensor memory above that wait --
must fit beside this kernel's columns (at most 96 per SM at the default forms). A consumer launched without the
attribute is unaffected.

## Launch facts

The entry states what a row count launches without launching it: three read-only answers, with `cfg_for`'s argument.

| fact | answer |
| --- | --- |
| `kernel_symbols_for(rows)` | the symbol of the kernel compiled for `rows`, as a one-element tuple; empty until that row count is compiled |
| `form_for(rows)` | the form as plain data: every field of the rendering `cfg_for` returns under its own name -- `GEOM` (a nested `dict`), `SPLIT_K`, `ROWS` (the row count of a rendering of one token tile; `0` in the token-grid rendering, whose row count is a launch argument), the resolved performance form (`MMA_M`, `STAGES`, `TOKEN_TILE`, `TMEM_COLS`, `PREWAIT_WEIGHTS`, `HOLD_TMEM`), the launch knobs `PDL` / `PDL_RELEASE`, the part's readings and `SCALE_FORM`. A fresh `dict` on every call |
| `launch_shape_for(rows)` | `(grid, block, shared_memory)`: grid `(OUT_FEATURES / MMA_M, split_k x ceil(rows / token tile), 1)` -- `split_k` along y in a call of one token tile (1 .. 32 rows), `split_k x ceil(rows / 32)` in a token grid (33 .. 8,192 rows) -- block `(256, 1, 1)` and the shared memory the launch reserves per thread block (the "shared memory per CTA" column of the pick tables above; in a token grid that of the form of 32 rows). For `ProjectionGeometry(4608, 8192)` at split 4 under the pick above: `((72, 4, 1), (256, 1, 1), 107904)` for one row, `((72, 4, 1), (256, 1, 1), 110976)` for 32 rows, `((72, 8, 1), (256, 1, 1), 110976)` for 33 .. 64 rows, `((72, 12, 1), (256, 1, 1), 110976)` for 65 .. 96 rows and `((72, 1024, 1), (256, 1, 1), 110976)` for 8,161 .. 8,192 rows. A profiler's kernel record of the launch reads the same three values |

At `ProjectionGeometry(4608, 8192)` and `ProjectionGeometry(8192, 2048)` the symbol names the weight's shape and
nothing of the split, the form or the row count: every rendering of one geometry shares it. Compare the form, not the
name. At the other served geometries the symbol carries the rendering right behind the kernel's name, inside its first
100 characters -- `cudnn_kernel_cutlass_frost_fp8_projection_decode_n16384k5120s1r6_m128g8t8c32_w1h1p1q1_...` reads out features
16384, in features 5120, split 1, 6 rows; weight tile 128, 8 stages, token tile 8, 32 tensor-memory columns; the
weight stream ahead of the wait, the late tensor-memory release, the dependent-launch attribute and the release, each
as 0 or 1 -- so two renderings that differ in any of these have two symbols; `form_for` still states the form. A
rendering of the per-channel-row form carries the token `v1` behind the four switches (`..._w1h1p1q1v1_...`), so the two
scale forms of one geometry and split never share a symbol. The token-grid rendering carries `r0` where a rendering of
one token tile carries its row count. A row
count outside 1 .. 8,192 is a typed decline (`ValueError` for one that is not a positive `int`, `NotImplementedError`
past 8,192), and none of the three compiles, launches or touches device memory.

## Support matrix

| question | answer |
| --- | --- |
| device | compute capability 10.x; every other capability is declined by name. Validated per class: `ProjectionGeometry(4608, 8192)`, `ProjectionGeometry(8192, 2048)`, `ProjectionGeometry(16384, 5120)` and `ProjectionGeometry(14336, 5120)` on cc 10.0, cc 10.3 and cc 10.7; `ProjectionGeometry(5120, 6144)` on cc 10.0 only -- it is admitted and unverified on cc 10.3 and cc 10.7. The five classes of the per-channel-row form on cc 10.0 (148 SMs, one visible device; CuTe DSL 4.8.0 compiling with CUDA 13.4 and with its CUDA 12.9 compiler flavor), on cc 10.3 (a GB300, 152 SMs) and on cc 10.7 (a VR200-class part, 212 SMs), the last two with CuTe DSL 4.8.0 compiling with CUDA 13.4. The token grid (33 .. 8,192 rows) was run at all twelve classes on cc 10.0, cc 10.3 and cc 10.7: its rows byte for byte against calls of one token tile, and the fp64 bound at 8,191 and 8,192 rows |
| geometry, split and scale form | the twelve byte classes above (seven per-tensor, five per-channel-row); any other geometry, split or scale form is declined by name, and the decline of a served geometry names the scale forms it is served in or the splits it is served at |
| rows | 1 .. 8,192 per call. 1 .. 32: one token tile, the row count a compile key (one rendering per row count). 33 .. 8,192: a grid of 32-row token tiles in one more rendering, the row count a launch argument -- a functional form, not a measured one. `compile()` covers all 33 renderings; 8,193 and up declined by name, never served by another kernel |
| dtypes | FP8 E4M3 weight and activation; one fp32 scale (per tensor), or one fp32 scale per weight row and one per activation row (`scale_form="per_channel_row"`); bf16 out; fp32 accumulation |
| layouts | contiguous operands, 32-byte aligned storage (4-byte for `scale` and for the two scale vectors), every operand on the entry's device; `out` exactly `[rows, OUT_FEATURES]`; `weight_scale` `[OUT_FEATURES]` or `[OUT_FEATURES, 1]`, `activation_scale` `[rows]` or `[R, 1]` with `R >= rows`, neither sharing a byte with `out` |
| tensor-memory release | per-tensor: early or late (the pick's, or a given `form=`); per-channel-row: late only, an early given form is declined by name. More than 32 rows: late in every class, whatever the pick or a given `form=` says for one token tile |
| weight tile | 64 or 128 rows per CTA (the pick's, or a given `form=`); per-channel-row at a split above one: 64 only, a given 128-row form is declined by name |
| determinism | bitwise replay and batch invariance at every row count 1 .. 32 of every class, on the parts each class was validated on; above 32 rows a row's bytes equal its bytes in a call of one token tile, at the row counts and on the parts the token grid was run on (the [status page](/operations/determinism)) |
| backward | none: an inference step |
| DSL | nvidia-cutlass-dsl >= 4.8.0 that provides the `cutlass.cute.experimental` layer the kernel is written on; the layer is probed by name before the kernel module is imported, and a DSL without it is declined by name. On cc 10.7 the DSL must compile with CUDA 13.4 or newer (its cu13 flavor); its CUDA 12 flavor has no target for that part and is declined by name before any compile |

Typed declines, all before any DSL import: `TypeError` for a non-tensor, a dtype or a `scale` that is not the pair in
the per-channel-row form; `ValueError` for a shape, an alignment, a device, a knob combination, a scale form outside the
two words or a scale vector that shares bytes with `out`; `NotImplementedError` for a row count, a geometry, a split, a
scale form a geometry is not served in, a memory layout, an operand whose lazy negative bit is set (`Tensor.is_neg()`,
for example `.imag` of a conjugated complex tensor: its values are the negation of the bytes the kernel reads and
writes), a part or a DSL the kernel does not serve. No copy is ever made to serve a layout.

The kernel is derived from FlashInfer's cluster split-K dense GEMM (Apache-2.0); the kernel file's header and
`THIRD_PARTY_LICENSES.txt` carry the notice and the list of changes.

Tests (both scale forms): `test/python/gemm/frost/projection_decode/test_fp8_projection_decode.py` (host declines,
config and pick pins, the launch facts against the configuration arithmetic and against the profiler's record of a
launch, the device cells, the warm stress behind the GPU's positive control) and
`test_fp8_projection_decode_determinism.py` (replay, batch invariance, the pick's byte neutrality -- with both
tensor-memory release orders in the per-tensor form -- and goldens).
Source: `python/cudnn/gemm/frost/projection_decode/`.
