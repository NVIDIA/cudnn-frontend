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

The current optimized route covers dense and `cu_seqlens`-packed BF16-activation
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

`final_states_out` must not share memory with `x`, `weight`, `bias`,
`cu_seqlens`, or `initial_states`. The final state is written after the forward
and the inputs are saved for backward, so an aliased output would corrupt them;
overlapping storage is rejected with `ValueError`.

Packed `cu_seqlens` values are validated on the device to avoid a host read.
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

The backward honors `torch.use_deterministic_algorithms`. By default dweight
and dbias accumulate with FP32 atomics in the scalar schedules (while the
bias-free streaming schedules already use deterministic partial reductions).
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
