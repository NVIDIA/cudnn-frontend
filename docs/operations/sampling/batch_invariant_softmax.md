# Batch-invariant softmax, log-softmax and token log-probabilities

**Experimental.** `cudnn.ops.sampling.softmax_forward(..., batch_invariant=True)`, `cudnn.ops.sampling.log_softmax_forward(..., batch_invariant=True)` and `cudnn.ops.sampling.log_probs_forward(..., batch_invariant=True)` run the batch-invariant row class `lse.row` on PyTorch tensors across SM100, SM103 and SM107 GPUs. Along the last dimension of a logits tensor, at an optional temperature, they compute the softmax, the log-softmax, and the natural log-probabilities of given token ids together with the row's log-sum-exp. A row's output bytes are a function of the row's values, the vocabulary size, the temperature, the datatypes and the GPU architecture alone: they do not change with the batch size, the row's position, its neighbors, the kernel configuration or the SM count. The three ops share one row maximum and one sum of exponentials, so a token's log-probability is bit for bit its element of the log-softmax row. With the filter keywords `top_k`, `top_p` and `min_p`, `log_probs_forward` instead returns each token's log-probability under the kept set of a truncated sampler, bit for bit the value the [batch-invariant token sampling](/operations/sampling/batch_invariant_sampling) ops return for the token they drew. Use them where a sampler and a trainer must agree on token probabilities bit for bit, for example when a training forward re-scores the log-probabilities of rollout tokens.

The numerical contract and output bytes match FlashInfer's `softmax`, `log_softmax` and `log_probs` with `batch_invariant=True` on the same architecture. Requires CuTe DSL 4.8.0 or newer; SM107 also requires a DSL bound to a CUDA 13.4 or newer compiler. Unsupported arguments, datatypes, shapes, devices and buffers raise `BatchInvariantUnsupportedError` (a `ValueError` subclass), `ValueError`, `NotImplementedError` or `ImportError` before any kernel launches (see [Errors](#errors)). Nothing falls back. `batch_invariant=True` is required: any other value, the default included, raises. The ops are forward-only: there is no backward, and the outputs carry no `grad_fn`.

## Numerical contract

```text
per row x_0 .. x_(N-1); 16-bit logits are widened to FP32 exactly; every arithmetic operation is FP32 rounded to
nearest even, except the two hardware approximations ex2 = ex2.approx.ftz.f32 and lg2 = lg2.approx.ftz.f32

c      = LOG2E                                no temperature        LOG2E = 0x3FB8AA3B (log2(e) rounded to FP32)
       = LOG2E / T                            temperature T         one scalar, or one value per row
m      = max_j x_j                            the maximum tree below; a NaN operand yields the other operand
z_j    = (x_j + (-m)) * c
e_j    = ex2(z_j)
s      = sum_j e_j                            the sum tree below, the same shape as the maximum tree
p_j    = cvt(e_j * (1 / s))                   softmax_forward; cvt rounds once to the output dtype (none for FP32)
logp_j = (z_j + (-lg2(s))) * LN2              log_softmax_forward, and log_probs_forward at j = the token id
lse    = (m * c + lg2(s)) * LN2               log_probs_forward(..., return_lse=True)     LN2 = 0x3F317218
```

Both reductions use one tree whose shape depends on `N` alone. Element `i = 256 * b + 8 * l + k` belongs to block `b`, lane `l` (`0 .. 31`) and slot position `k` (`0 .. 7`):

1. Each `(b, l)` slot folds its 8 elements in order `k = 0, 1, ..., 7`, starting from the identity (`-inf` for the maximum, `+0` for the sum).
2. Each lane combines its slot values over the blocks as a balanced pairwise tree, adjacent pairs first. The block count is `ceil(N / 256)` rounded up to a power of two; absent blocks drop out.
3. The 32 lane values combine as a balanced pairwise tree, adjacent pairs first.

Elements at `i >= N` are absent. Every kernel configuration the dispatcher can pick (threads per row, rows per CTA, vector width, fragments kept in registers, re-read, or staged in shared memory, and clusters of 2 to 16 CTAs per row) evaluates this tree, so the configuration, which depends on the row count and the SM count, never changes a bit.

Corner cases follow from the chain: a NaN logit makes the row NaN (it drops out of the maximum and propagates through the sum); a `+inf` logit or a row of `-inf` logits gives a NaN row; a `-inf` logit has probability `+0` and log-probability `-inf`; a token id outside `[0, N)` gives a NaN log-probability.

With `top_k`, `top_p` or `min_p`, `log_probs_forward` computes the row's [kept set](/operations/sampling/batch_invariant_sampling#kept-sets) under those filters and its kept mass `mass` (the sum tree above over the kept `e_j`, the dropped ones counting `+0`), and returns `(z_t + (-lg2(mass))) * LN2` for a kept token, `-inf` for a token outside the kept set, and NaN for an id outside `[0, N)` or a row whose kept mass is not a positive finite number. A NaN logit gives NaN values in every filter set and order; FlashInfer e9d1911de's `log_probs` can return finite values for such a row under a top-k cut that runs first. `top_k >= N` keeps the whole row, so the kept mass is `s` and every value is the unfiltered log-probability (bit for bit; a NaN may carry another bit pattern); `top_p >= 1` keeps every positive `e_j`, which gives the same values except `-inf` for a token whose `e_t` is zero.

The ops agree with each other bit for bit: `log_probs_forward` is the `log_softmax_forward` row read at the token ids; `softmax_forward(x, out_dtype=torch.float32)` of a 16-bit `x` equals `softmax_forward(x.float())`, because the leaves are the exact widenings; and the 16-bit log-softmax row is the FP32 row rounded once to nearest even.

## Usage

```python
import torch
import cudnn

V = 151936
logits = torch.randn(4, V, device="cuda", dtype=torch.bfloat16)
temperature = torch.tensor([0.7, 1.0, 1.3, 0.9], device="cuda")  # FP32, one value per row
token_ids = torch.randint(0, V, (4,), device="cuda")              # int64, one id per row

probs = cudnn.ops.sampling.softmax_forward(logits, temperature, batch_invariant=True)["probs"]  # BF16 [4, V]
probs32 = cudnn.ops.sampling.softmax_forward(logits, 0.7, batch_invariant=True, out_dtype=torch.float32)["probs"]  # FP32 [4, V]
row = cudnn.ops.sampling.log_softmax_forward(logits, temperature, batch_invariant=True)["log_probs"]  # FP32 [4, V]
logp, lse = cudnn.ops.sampling.log_probs_forward(logits, token_ids, temperature, batch_invariant=True, return_lse=True)  # FP32 [4], [4]

# A training forward that overrides a 16-bit log-softmax: the FP32 row rounded once to BF16
row_bf16 = cudnn.ops.sampling.log_softmax_forward(logits, batch_invariant=True, out_dtype=torch.bfloat16)["log_probs"]
```

Caller-owned outputs are written in place and returned as given, and a warm call can be captured into a CUDA graph:

```python
out = torch.empty(4, device="cuda")  # FP32, the shape of token_ids
cudnn.ops.sampling.log_probs_forward(logits, token_ids, temperature, batch_invariant=True, out=out)  # eager call first

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    cudnn.ops.sampling.log_probs_forward(logits, token_ids, temperature, batch_invariant=True, out=out)
graph.replay()  # refill logits, token_ids and temperature in place between replays

cudnn.ops.sampling.softmax_forward(logits, batch_invariant=True, out=logits)  # in place: the out-of-place bytes
```

For a sampler and a trainer to agree bit for bit, both pass the same logits bits with the same temperature on the same GPU architecture: either the raw logits and the temperature (the class scales inside its chain) or identically pre-scaled logits and `temperature=None`. The normalizer runs over the row as given, and `N` is part of the specification, so slice the padded rows of an lm_head output to the vocabulary first. Replace a greedy row's temperature of 0 by `1.0` (or call without a temperature) before the call.

## Parameters and return values

```python
softmax_forward(logits, temperature=None, *, batch_invariant=False, out_dtype=None, out=None, enable_pdl=None)
log_softmax_forward(logits, temperature=None, *, batch_invariant=False, out_dtype=None, out=None, enable_pdl=None)
log_probs_forward(logits, token_ids, temperature=None, *, batch_invariant=False, return_lse=False, out=None, lse_out=None, enable_pdl=None, top_k=None, top_p=None, min_p=None, filter_apply_order="top_k_first")
```

| Argument | Description |
| --- | --- |
| `logits` | BF16, FP16 or FP32 CUDA tensor of shape `(..., N)` with `0 < N < 2^31`; the leading dimensions are the rows (`M` rows in total). Every vocabulary up to `2^21` is served at every row alignment; a longer row is served when its alignment admits a kernel configuration and raises otherwise. The rows must fit one launch: its CTAs (one per row or group of rows, times the CTAs a row spans: up to 16 for long rows) are at most CUDA's grid-X limit of `2^31 - 1`; more rows raise. |
| `token_ids` | `log_probs_forward` only: `int32` or `int64` ids of shape `logits.shape[:-1]` (one id per row) or `logits.shape[:-1] + (K,)` with `1 <= K <= 1024` (`K` ids per row, one launch). Each multiple of 32 ids up to 1024 compiles its own kernel; pass a longer list as several calls, since an id's log-probability does not depend on the other ids. |
| `temperature` | `None`; a positive Python number that rounds to a normal finite FP32 value; or an FP16, BF16, FP32 or FP64 tensor with one value per row, of shape `(M,)` or `logits.shape[:-1]`, or a single value for every row. Tensor values are not validated on the device: see [Inputs, copies and caller-owned outputs](#inputs-copies-and-caller-owned-outputs). |
| `batch_invariant` | Must be `True`. |
| `out_dtype` | `softmax_forward`: `None` or `logits.dtype` for probabilities in the logits dtype, `torch.float32` for the FP32 probabilities before the output conversion. `log_softmax_forward`: `None` or `torch.float32` for the FP32 row, the 16-bit `logits.dtype` for the row rounded once to it. Any other value raises. |
| `return_lse` | `log_probs_forward` only: also return the row's natural log-sum-exp of `x / T`, from the same launch. |
| `out` | Optional caller-owned output buffer, written in place and returned as given: the probabilities or the log-softmax row (the output dtype, shape `logits.shape`, 16-byte aligned; it may be `logits` itself when the dtypes match: the same dtype, shape, strides and start address), or the token log-probabilities (FP32, the shape of `token_ids`, 4-byte aligned). |
| `lse_out` | `log_probs_forward` only: optional caller-owned FP32 buffer of shape `logits.shape[:-1]` (4-byte aligned) for the log-sum-exp; requires `return_lse=True`. |
| `enable_pdl` | Programmatic dependent launch (PDL). `None` enables it on every supported GPU and `False` disables it; `CUDNN_FRONTEND_DISABLE_PDL=1` disables it for every call. PDL changes when the kernel may start, never what it computes. |
| `top_k`, `top_p`, `min_p` | `log_probs_forward` only: optional filters of a truncated sampler, as the [token sampling ops](/operations/sampling/batch_invariant_sampling#parameters-and-return-values) take them (a Python number, or a tensor of one value or one value per row). With any of them the output is the kept-set log-probability: one id per row (`token_ids` of shape `logits.shape[:-1]`), no `return_lse` or `lse_out`, and a vocabulary up to `2^20` for 16-bit logits or `2^19` for FP32 logits. |
| `filter_apply_order` | `log_probs_forward` only, read with a filter: `"top_k_first"` (top-p measured on the top-k kept mass) or `"joint"` (both on the whole row). |

Each op returns a `TupleDict` that unpacks in the order below and also indexes by name:

| Op | Returns |
| --- | --- |
| `softmax_forward` | `probs`: shape `logits.shape`, the logits dtype or FP32 (`out_dtype`). |
| `log_softmax_forward` | `log_probs`: shape `logits.shape`, FP32 or the 16-bit logits dtype (`out_dtype`). |
| `log_probs_forward` | `log_probs`: FP32, the shape of `token_ids` (with a filter: the kept-set log-probabilities). `lse` (only with `return_lse=True`, without a filter): FP32 of shape `logits.shape[:-1]`. |

An empty batch (`M = 0`) returns outputs of these shapes without a launch.

## Inputs, copies and caller-owned outputs

The ops read their inputs in place when they are in the kernel's form and copy them otherwise. A copy changes where the values live, never the values or the output bytes:

- **Logits.** Rows with unit stride along the vocabulary whose start addresses are aligned to the kernel's vector loads are read in place, including the `[..., :N]` view of a wider padded tensor; rows that start at 16-byte aligned addresses (a 16-byte aligned base and a row stride that is a multiple of 16 bytes) qualify at every vocabulary. Logits that cannot be viewed as `(M, N)` rows with unit stride, or whose base address or row stride is not aligned, are copied first. Pass contiguous, 16-byte aligned logits to avoid the copy.
- **Token ids.** Ids on any device are accepted; ids that are not a contiguous `int64` tensor on the logits' device are converted to one. Pass contiguous `int64` ids on the logits' device to avoid the copy.
- **Temperature.** A contiguous FP32 tensor of shape `(M,)` on the logits' device is read in place; any other tensor form is converted to one (FP64 values rounded to nearest even, a single value broadcast to every row, a tensor on another device copied). A Python number is rounded to FP32 and `LOG2E` is divided by it on the host, with the same bits as the device's division; it must round to a positive normal finite FP32 number, which keeps the scale `LOG2E / T` positive and finite. A number that rounds to zero or infinity raises `ValueError`: its scale is infinite or zero, and the row would be NaN in some kernel configurations and not in others. A number that rounds to a subnormal raises `ValueError` too, although its scale is finite from about 4.24e-39 up (1.23e38 to 3.40e38). Tensor values are not validated on the device, because a check would need a host synchronization: every value, after rounding to FP32 (FP64 values included), must be a positive normal finite number with a positive finite scale. A `0` gives a NaN row; a negative, subnormal or non-finite value gives an undefined row.
- **Filters.** `top_k`, `top_p` and `min_p` are read in place or converted as for the [token sampling ops](/operations/sampling/batch_invariant_sampling#inputs-copies-and-caller-owned-outputs).
- **Negative views.** Logits, token ids, a temperature tensor or filter tensors that carry PyTorch's negative bit are read by their logical values, through a copy.

`out` and `lse_out` are caller-owned buffers, written in place and returned as given inside the `TupleDict`, so a step allocates no output and a captured CUDA graph replays into them. A buffer must be on the logits' device and have exactly the output dtype and shape, be contiguous and meet the alignment above; one that does not fit raises `ValueError` and is never replaced by a copy. The row output may be the logits tensor itself (`softmax_forward(x, out=x)`, `log_softmax_forward(x, out_dtype=x.dtype, out=x)`), that is, a buffer with the logits' dtype, shape, strides and start address: every element is written after it was read, so the in-place call gives the out-of-place bytes. Any other overlap between an output and an input, or between two outputs, raises `ValueError`, including a buffer that spans exactly the logits' bytes with another element layout (an FP32 view of a strided 16-bit tensor's storage). Inputs are checked as passed, before any conversion copies them: a temperature tensor that overlaps an output (for example `temperature=out[:, 0]`) raises too. A buffer that requires grad or an inference tensor outside `torch.inference_mode()` raises `ValueError`, because the kernel writes outside autograd, and so does a negative view, whose stored values are the negated logical ones. A write into an accepted buffer advances its autograd version counter, as an in-place PyTorch operation does, so a backward pass that saved the buffer raises PyTorch's in-place error. Without the buffers the ops allocate their outputs with PyTorch's allocator.

## Streams, CUDA graphs and PDL

- The kernel runs on the current PyTorch stream of the logits' device and is compiled for that device's architecture, whichever device is current. On a host whose CUDA device 0 has another architecture, the CuTe DSL builds for device 0 unless `CUTE_DSL_ARCH` names the GPU's target: set it (for example `CUTE_DSL_ARCH=sm_100a`), or the call raises `NotImplementedError`.
- With the temperature, the token ids and the filter tensors on the logits' device, the host path reads nothing back from the device and never synchronizes, so a warm call can be captured into a CUDA graph; a CPU tensor is copied with a synchronizing host-to-device copy. Run one eager call with the shapes you capture first: the first call of a kernel configuration compiles it, and the configuration depends on the row count and the SM count. Keep the temperature tensor, the token ids and the filter tensors on the logits' device while capturing. A Python-number temperature (a launch argument) or filter value (a constant tensor the call fills) stays fixed in the graph; pass per-row tensors to change them between replays.
- Under capture, the outputs and copies the ops allocate come from the graph's private memory pool.

## Errors

| Condition | Raises |
| --- | --- |
| `batch_invariant` is not `True` | `BatchInvariantUnsupportedError` |
| Logits on a non-CUDA device | `BatchInvariantUnsupportedError` |
| A GPU other than SM100, SM103 or SM107 | `NotImplementedError` |
| A supported GPU the CuTe DSL does not build for in this process: CUDA device 0 has another architecture and `CUTE_DSL_ARCH` does not name the GPU's target | `NotImplementedError` naming the device |
| A CuTe DSL below 4.8.0 or without the GPU's target, or on SM107 a DSL bound to a compiler below CUDA 13.4 | `ImportError` naming the version |
| A logits, temperature or token-id dtype outside the contract, a logits tensor of rank 0, a vocabulary outside the served range, more rows than one launch covers (CUDA's grid-X limit of `2^31 - 1` CTAs), more than 1024 token ids per row, an unsupported `out_dtype` | `BatchInvariantUnsupportedError` |
| A temperature that is neither a tensor nor a real number (a string or a bool, for example), a Python temperature that does not round to a positive normal finite FP32 number, a temperature tensor or token ids of the wrong shape, an `out` or `lse_out` buffer that does not fit, requires grad, is an inference tensor outside `torch.inference_mode()` or is a negative view, an output that overlaps an input as passed (the temperature tensor and token ids included) or another output, other than the row output being exactly the logits tensor, `lse_out` without `return_lse=True` | `ValueError` |
| With `top_k`, `top_p` or `min_p`: `return_lse=True` or an `lse_out`, token ids of another shape than one per row, a filter value that is neither a tensor nor a real number (a string or a bool, for example), a `top_k` outside the `int32` range, a `top_p` or `min_p` that is not a number at least 0 that rounds to a finite FP32 number (an integer beyond the float range included), a filter tensor of the wrong shape, a `filter_apply_order` other than `"top_k_first"` and `"joint"` | `ValueError` |

`BatchInvariantUnsupportedError` subclasses `ValueError`, so `except ValueError` catches every input error; it is importable from `cudnn.sampling.batch_invariant`. Each message names the class (`lse.row`, or `sample.icdf.v1+support.row.v1` for `log_probs_forward` with a filter) or the argument, and the limit.

## Guarantees and qualification

On a given GPU architecture and software stack, a row with identical values, vocabulary size, temperature, filter values and datatypes gives identical output bytes alone or in any batch, at any position, next to any neighbors (NaN neighbors included), under every kernel configuration and SM count, with or without PDL, in place or out of place, and across repeated launches and CUDA-graph replays. The two hardware approximations `ex2` and `lg2` are defined per architecture, so the bytes are specified per architecture.

The fingerprint names the numerical specification. `softmax_fingerprint(N, dtype, temperature, out_dtype=None)`, `log_softmax_fingerprint(N, dtype, temperature, out_dtype=None)` and `log_probs_fingerprint(N, dtype, temperature)` in `cudnn.sampling.batch_invariant` take the vocabulary size, the logits dtype and whether a temperature enters the scale (`True` or `False`), and return a string `lse-row-<16 hexadecimal digits>`: a structural hash of the specification's chain and trees, which changes with `N`, the logits dtype (through the output conversion), the temperature form and the 16-bit log-softmax output, and never with the batch, the configuration or the SM count. Two calls with the same fingerprint, the same logits bits and the same temperature on the same architecture produce the same bytes. The fingerprints equal FlashInfer's for the same op and dimensions:

```python
import torch
from cudnn.sampling.batch_invariant import log_probs_fingerprint, softmax_fingerprint

softmax_fingerprint(300, torch.bfloat16, False)       # "lse-row-89aa36214ccfeb63"
log_probs_fingerprint(32000, torch.bfloat16, False)   # "lse-row-c5477bcc11e0e90c"
```

With a filter, `log_probs_forward`'s receipt is `fingerprint("log_probs", N=N, dtype=dtype, temperature=temperature, top_k=..., top_p=..., min_p=..., filter_apply_order=...)` from the same module: the row class's fingerprint joined with the kept-set class's (`lse-row-<16 hexadecimal digits>+support-row-<16 hexadecimal digits>`), in which the presence of each filter and the order enter, never the filter values; see the [token sampling page](/operations/sampling/batch_invariant_sampling#guarantees-and-qualification).

A Lean 4 model in `test/python/sampling/cutedsl/lean/` proves, for every placement that satisfies the model's hypotheses `PlacementOK` and `CoordsOK` (the single-CTA and cluster families do: `placement_ok`, `placementCluster_ok`), that it computes the specification's maximum and sum (`max_invariance`, `sum_invariance`), carries this through the output chains (`lse_end_to_end`, and `lse_bits_equal` under any commutative interpretation of the primitives), and shows that filling the absent elements with `-inf` leaves the bits unchanged under the identity hypotheses the specification states (`max_padded_bits`, `sum_padded_bits`); generated cases tie the model to the Python specification and schedule, and the re-reading group forms are checked against the same trees in Python. The kernels' arithmetic, the two hardware approximations, shared-memory reuse, and CUDA-graph behavior are verified independently by the L0/L1 test suite in `test/python/sampling/cutedsl/`, which compares raw bytes against an exact CPU model of the class and against FlashInfer. Device qualification is tracked in the [determinism support matrix](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).

The kernels in `python/cudnn/sampling/batch_invariant/` adapt FlashInfer's `flashinfer/batch_invariant/sampling/`; see [LICENSING.md](../../../LICENSING.md).
