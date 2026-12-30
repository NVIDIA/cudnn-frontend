# Causal Conv1d

`cudnn.ops.causal_conv1d` is the model-facing full-sequence operation. Its
tensor and state semantics match the commonly consumed `causal-conv1d`
interface:

- `x[B, D, T]`
- `weight[D, W]` and optional `bias[D]`
- reserved `seq_idx[B, T]` compatibility keyword (currently only `None` is
  accepted)
- optional packed `cu_seqlens[N + 1]` (mutually exclusive with `seq_idx`)
- dense state: optional `initial_states[B, D, W - 1]` and returned
  `final_states[B, D, W - 1]`
- packed state: optional `initial_states[N, D, W - 1]` and returned
  `final_states[N, D, W - 1]`, where `N = len(cu_seqlens) - 1`

Model implementations that already own contiguous channel-last `[B, T, D]`
storage pass its `transpose(1, 2)` view. The public shape stays `[B, D, T]`,
while the current native implementation receives the original storage without
a copy.

The token rows may also stand at a pitch inside a wider buffer: `x` is then the
`transpose(1, 2)` view of a 16-byte-aligned slice `buffer[B, T, P][:, :, offset : offset + D]`,
where `P > D` is the number of elements from one token row to the next (for
example slicing `VKQ` out of a fused projection `zVKQba`). The optimized route
reads such rows where they are in both inference and training (forward and
backward) when

- the channel stride is one, `T > 1`, and every token row, across batch rows as
  well, starts `P` elements after the row before it (the batch axis steps
  `T * P` when `B > 1`);
- `P` is a multiple of eight elements and the first row is 16-byte aligned; and
- the addressed span fits the schedule's indexing limits (`B * T * P <= 2**31 - 1`
  for the scalar forward schedule and for backward).

The result is a dense tensor of the call (`[B, D, T]` over contiguous
`[B, T, D]` storage), produced without a copy before or after the convolution;
the wider buffer is left as it is. The pitch is part of the compiled plan, so
each distinct pitch compiles once. Every other non-contiguous layout is not
taken by the optimized route: a stateful or packed call then declines with
`NotImplementedError`, and a plain call uses the cuDNN library's primitive.
That primitive takes activations, filter and bias of one dtype, so a plain call
with BF16 activations and an FP32 filter has no route left and declines with
`NotImplementedError` as well.

The optimized route reads and writes storage. A lazy negative view
(`Tensor.is_neg()`) stores the negation of its values behind the layout of the
tensor it views, and a zero tensor (`Tensor._is_zerotensor()`) has a layout and
no storage. A call whose `x`, `weight`, `bias` or `cu_seqlens` is one of the
two is not taken by the optimized route either, contiguous or at a pitch: it is
served or declined as described above.

```python
from cudnn.ops import causal_conv1d, causal_conv1d_is_supported

if causal_conv1d_is_supported(x, weight, bias, activation="silu"):
    output = causal_conv1d(x, weight, bias, activation="silu")
output, final_states = causal_conv1d(
    x,
    weight,
    bias,
    initial_states=initial_states,
    return_final_states=True,
    activation="silu",
)
```

`cudnn.ops.causal_conv1d_is_supported` mirrors the `causal_conv1d` signature and
returns whether the native zero-copy route supports the given tensors, strides,
options, device architecture, and runtime dependencies without triggering
compilation or reading device memory.

The returned width-four ``final_states[B, D, 3]`` can be passed directly to
``cudnn.ops.causal_conv1d_update`` for the next token. The update operation
mutates that state in place; no layout conversion is required.

The result is an ordinary Tensor or tuple. Kernel compilation, architecture
class names, schedule choice, workspace allocation, intermediate result
wrappers, and CUDA stream handles are backend details.

The default `backend="auto"` route covers dense and `cu_seqlens`-packed BF16-activation
width-four SiLU forward and backward, including mathematical `W - 1` initial
and final state. Weights may be BF16, or FP32 without bias (BF16 activations
with an FP32 depthwise filter); the FP32-weight epilogue is only tested without
bias, so an FP32 weight with bias declines explicitly. BF16 activations with an
FP32 filter are served by the optimized route only: the cuDNN library's
primitive takes one dtype for activations, filter and bias. Wherever the
optimized route is not taken, such a call declines with `NotImplementedError`,
plain, stateful or packed. The implementation adapts
state to a private full-width buffer without exposing its storage or layout.
`seq_idx` remains reserved and declines explicitly until a matching backend
exists.

The optimized route runs on compute capabilities 8.0, 8.6, 8.7, 8.9, 9.0,
10.0, 10.3, 10.7, 11.0, 12.0, and 12.1. Compute capability 10.7 compiles for
its own target, so there the route additionally needs a CuTe DSL build that
names that target and binds a CUDA 13.4 or newer compiler; without one the
route is not taken (a stateful or packed call then declines with
`NotImplementedError`, and a plain call uses the cuDNN library's primitive, or
declines likewise when its filter is FP32 with BF16 activations).
When the loaded cuDNN library reports that it does not support a call on the
device (a status of its `NOT_SUPPORTED` family), `cudnn.ops.causal_conv1d`
raises `NotImplementedError` naming the compute capability and the status;
every other library error is raised unchanged.

`backend="auto"` runs a dense call without initial or final state on the
[SE backend](#se-backend) whenever dense SE admits it, for inference and for
training. Two kinds of training call are exceptions and take the routes
below: deterministic training, because the dense SE backward reduces parameter
gradients with atomics; and a single sequence of at least 8192 tokens without
bias and with a channel count that is a multiple of 512, where the native
backward streams the sequence and is faster.

Other calls run inference on SE whenever SE admits them. That covers packed
calls, and dense calls with state and channel-last storage, which are viewed
as packed without a copy. A call is differentiable when any of `x`, `weight`,
`bias` or `initial_states` requires grad. Such calls keep the backward of the
route described above. Without initial or final state, their forward runs on SE
when SE admits it; that backward recomputes the pre-activation from `x`,
`weight` and `bias` and never reads the output, so the gradients are unchanged.
They use SE for the backward only for calls that route would reject: packed or
stateful calls outside BF16 width-four SiLU. Calls that SE does not admit run
on the route described above.

`final_states_out` must not share memory with `x`, `weight`, `bias`,
`cu_seqlens`, or `initial_states`. The final state is written after the forward
and the inputs are saved for backward, so an aliased output would corrupt them;
overlapping storage is rejected with `ValueError`.

For `backend="auto"`, packed `cu_seqlens` values are validated on the device to avoid a host read.
Zero-length sequences (repeated offsets) are accepted, including more
sequences than tokens: such a sequence produces no output tokens, its final
state equals its initial state (zeros when `initial_states` is omitted), and in
backward its final-state gradient passes to its initial-state gradient.
The pack as a whole still needs at least one token: an all-empty pack
(`total_T == 0`) raises `NotImplementedError`.
Malformed metadata—a first offset other than zero, a final offset other than
the runtime token total, or decreasing offsets—executes a device trap. The resulting sticky CUDA failure is not a
recoverable Python exception; the process must discard that CUDA context before
continuing GPU work.

The default backend honors `torch.use_deterministic_algorithms`. By default
dweight and dbias accumulate with FP32 atomics in the scalar schedules (while
the bias-free streaming schedules already use deterministic partial reductions).
When deterministic algorithms are enabled, both bias-free and biased calls
select a deterministic partial-reduction route (unique per-tile FP32 partials
followed by a fixed-order reduction for dweight and optional dbias).

## Cake backend

`causal_conv1d(..., backend="cake")` opts into the vendored deterministic Cake
kernels. `backend="auto"` retains the default route. The Cake path computes
width-four depthwise causal convolution followed by SiLU; tap 3 multiplies
the current token. Dense batches reset history at each batch boundary. Packed
calls use `cu_seqlens` and reset history at every sequence boundary.

```python
from cudnn.ops import causal_conv1d

# x_btd is contiguous BF16 [batch, tokens, channels].
y_bdt = causal_conv1d(x_btd.transpose(1, 2), weight, bias, "silu", backend="cake")
```

Requires CUDA toolkit 13.4+, Torch, TVM-FFI, and an available Cake route on
SM100a/SM103a/SM107a. Weight is contiguous FP32 or BF16 `[channels, 4]`; bias
is optional contiguous FP32 or BF16 `[channels]`. Channel count is divisible
by eight. Input storage must be contiguous BTD, passed as its BDT transpose;
addresses are 16-byte aligned. There are no layout copies or dtype casts.
Tokens, channels and sequence count must fit positive signed int32 values.
Empty inputs/sequences, `seq_idx`, initial state, and returned state are
unsupported. A route absent from an architecture's manifest raises at preparation.

Packed prefix sums are contiguous CUDA int32, start at zero, end at the total
token count, and increase strictly. A device validator checks these values
before every forward/backward launch. Invalid values cause an asynchronous CUDA
error; they are never read on the host.

Autograd is supported for native BTD gradients (BDT transpose at this API).
A broadcast or other non-native gradient raises with a layout error. Parameter
gradients have their parameter's dtype and use a fixed reduction order. The SiLU
weight-gradient derivative uses the recomputed FP32 preactivation. Double
backward is unsupported. The default backend's support and dispatch are unchanged.

### Prepared Cake execution

`cudnn.causal_conv1d_cake.api.CausalConv1dPlan(tokens, channels, sequences,
weight_dtype=torch.float32, bias_dtype=None, device=None)` prepares the exact
forward/backward route. Its inputs are contiguous `[tokens, channels]`, with
an explicit packed prefix tensor even for dense batches. It exposes:

- `get_workspace_size()`: bytes in a contiguous uint8 workspace.
- `forward(x, weight, cu_seqlens, out, workspace, *, bias=None, stream=None)`.
- `backward(dy, x, weight, cu_seqlens, dx, dweight, workspace, *, bias=None,
  grad_bias=None, stream=None)`.

Prepare once outside CUDA Graph capture. Execution writes caller outputs and
scratch, has no device allocation or host synchronization, and supports capture
and the selected Torch stream. Forward clears its work counters on that stream.
Every buffer is validated before launch; output/scratch storage must not overlap
any input or each other. Concurrent calls require separate scratch. The semantic
wrapper (`backend="cake"`) caches plans and dense prefix tensors per shape/dtype/device
so warmed-up calls are also safe to capture in CUDA Graphs; it allocates outputs
and scratch on the current stream.

The deterministic package is copied unchanged from
[miles-ext-kernels at f55fb996](https://github.com/radixark/miles-ext-kernels/tree/f55fb99674be5edb0e1f6a0e4d6a911335da86ce/miles_ext_kernels/cake/_vendor/cake_causal_conv1d_det_train),
with build manifests and file hashes in `_cake/_vendor/VENDORED_CAUSAL_CONV1D.json`.
No Miles or FlashInfer installation is required.

## SE backend

`causal_conv1d(..., backend="se")` selects the CuTe DSL SE implementation.
It supports autograd and `torch.compile`. CuTe DSL 4.8.0 or newer is required. SM107 additionally requires
the DSL CUDA compiler version 13.4 or newer; the CUDA 12 compiler flavor
declines before JIT compilation, regardless of the Torch runtime version.
In eager calls, a lazy negative view or a zero tensor among the operands raises
`NotImplementedError` naming the operand; pass `t.resolve_neg()` or a materialized
tensor instead. Under `torch.compile` these operands are not checked.
`b2b_causal_conv1d(..., backend="se")` does the same.

```python
# Dense: channel-last physical storage runs without a copy.
y = causal_conv1d(x_btd.transpose(1, 2), weight, bias, "silu", backend="se")

# Packed: x_tc concatenates the sequences without padding.
y, final = causal_conv1d(
    x_tc.T[None], weight, bias, "silu", backend="se",
    cu_seqlens=offsets, initial_states=initial,
    return_final_states=True,
)
```

Packed calls support matching FP16, BF16, or FP32 activations and parameters,
filter widths 2 through 8, and identity or SiLU activation. Channels must be
positive and divisible by eight. The existing packed schedules admit
SM80/86/89/90/100/103/107/120. Initial and final history contain exactly `W - 1`
samples. Input, weight, bias, and initial-history gradients are supported;
double backward is unsupported. Strided packed inputs use the existing scalar
or tiled schedules. The wrapper preserves dense input memory formats when
returning its output.

Offsets are contiguous CUDA int32 values on the input device. They start at
zero, end at the token count, and are nondecreasing. Repeated offsets represent
empty sequences. An all-empty pack is supported. Offset values are checked
on the device without a host read; invalid values cause a device trap and
invalidate the CUDA context. Every replay reads the current offsets.

Dense SE admits matching FP16, BF16, FP32, or FP64 activations and parameters,
identity or SiLU activation, and positive batch, channel, and token counts.
Channel-last physical storage runs without a copy and accepts filter widths 2
through 128. Any other storage runs on a contiguous `[B, D, T]` tensor, copied
when the input is strided, and accepts widths 2 through 256. Tensors must be
16-byte aligned. These calls are admitted on SM80/86/89/90/100/103/120; there,
outputs and input gradients have the same bits as the cuDNN library's direct
causal-convolution kernels with NVRTC 13.4 through 13.6. Each distinct shape
compiles its own kernel on first use.

BF16 width-four SiLU with channel-last storage and a channel count divisible
by eight is the tuned dense configuration. It is also admitted on SM107 and
prepares a contiguous `[4, channels]` filter for forward, saved for backward.
Dense backward copies a broadcast output gradient, or one that starts off a
16-byte boundary, at the allocating autograd boundary. Dense initial/final
history is not supported by this route; use an equivalent packed call when
history is needed.

Packed backward with contiguous tokens copies a broadcast, column-major, or
misaligned output gradient into row-major storage once, so the gradient's layout
changes neither the schedule nor the gradient bits. Strided tokens read the
gradient in place.

For contiguous BF16, width-four SiLU packed backward on SM100/SM103/SM107, the persistent
schedule is selected at 8192 or more tokens and 768 or 2048 channels, with no
state gradients. Other cases retain the tiled schedules. On SM103/SM107, dense
backward uses the persistent schedule at 2048 channels and at least 100 million
activation elements, with more than one token per sequence. The kernel retains its input
and pending-gradient windows in registers across eight-token TMA stages.

The BF16 K4 SiLU parameter reduction on SM100/SM103/SM107 assigns each filter tap
and bias gradient to separate thread blocks. Each output retains its fixed
split-sum order. Small tiled calls cap the split count at the number of
64-token tiles; packs with 256 channels and 4096–8191 tokens use one split
per tile. FP32 parameter outputs retain FP64 final accumulation.

Packed parameter gradients and the persistent dense path use fixed-order
reductions. They are repeatable for a fixed configuration. Parameter gradients
can change bits when sequence packing or reduction grouping changes. The
small dense tiled path uses atomic parameter reductions and rejects strict
`torch.use_deterministic_algorithms(True)`; `warn_only=True` permits it with a
warning. These modes do not promise agreement with another backend's bits.

The BF16 persistent parameter path accumulates in FP32 without compensation.
Cake's corresponding path uses compensated intermediate sums and an FP64
final reduction. Performance comparisons therefore need separate numerical
checks; matching the output dtype does not establish equal worst-case
accumulation error. See the [determinism support page](../determinism.md) for
validated guarantees and the test coverage report for hardware-specific results.

Dense calls also require legal CUDA launch geometry: batch and the selected
forward token-tile count must each fit 65535, and channels must leave room for
signed int32 tile arithmetic. A call that requires gradients must also fit the
tiled backward's 32-token tiles within 65535. Unsupported geometry raises before
compilation; packed offsets avoid the dense batch-grid limit.

The backward schedule sizes persistent work from the current CUDA stream's
SM resource count. A green-context stream therefore uses its partition's
SM count. Calls on cold autograd threads bind that stream's execution
context before driver queries and kernel launches.

Callers own green-context creation, memory placement, and sharding. SE does
not allocate localized memory or split a packed call automatically. Split
at sequence boundaries and keep each sequence's history with that sequence.
Parameter gradients require a reduction across shards; changing this
reduction grouping can change their bits. Destroy captured graphs and free
allocations and allocator caches associated with an external stream before
destroying the stream or green context.

Green-context qualification used a CUDA 13.6 runtime with Torch 2.14.1.
Torch's bundled CUDA 13.0 runtime produced stream-context diagnostics under
Compute Sanitizer, including in a Torch-only control; that runtime
combination is not qualified for this green-context path.
