# Batch-invariant token sampling

**Experimental.** Seven ops draw one token per row of probabilities or logits with `batch_invariant=True`, on PyTorch tensors across SM100, SM103 and SM107 GPUs:

- `cudnn.ops.sampling.from_probs_forward` and `cudnn.ops.sampling.from_logits_forward` draw from the whole row by the inverse cumulative distribution (the draw class `sample.icdf.v1`);
- `cudnn.ops.sampling.top_k_from_probs_forward`, `cudnn.ops.sampling.top_p_from_probs_forward`, `cudnn.ops.sampling.min_p_from_probs_forward`, `cudnn.ops.sampling.top_k_top_p_from_probs_forward` and `cudnn.ops.sampling.top_k_top_p_from_logits_forward` first select the row's top-k, top-p or min-p kept set (the kept-set class `support.row.v1`) and then draw from the kept weights, in one launch.

A row's token is a function of the row's values, the row's `(seed, offset)` key, the filter values, the vocabulary size, the temperature, the datatypes and the GPU architecture alone: it does not change with the batch size, the row's position, its neighbors, the kernel configuration or the SM count. The random stream belongs to the classes: each output row is keyed by its own `(seed, offset)` pair, and no batch or slot term enters it, so a request draws the same tokens however it is batched. The logits ops can also return the drawn token's log-probability, bit for bit the value `cudnn.ops.sampling.log_probs_forward` gives that token, and after a truncation its log-probability under the kept set, which `log_probs_forward` with the same `top_k`, `top_p` and `min_p` reproduces. Use them where a sampler must draw reproducible tokens under dynamic batching, and where a trainer re-scores sampled tokens with the probabilities they were drawn with.

The numerical contract and the output bytes (tokens, validity, log-probabilities and kept-set log-probabilities) match FlashInfer's `sampling_from_probs`, `sampling_from_logits`, `top_k_sampling_from_probs`, `top_p_sampling_from_probs`, `min_p_sampling_from_probs`, `top_k_top_p_sampling_from_probs` and `top_k_top_p_sampling_from_logits` with `batch_invariant=True`, for the same `(seed, offset)` keys on the same architecture, on every case compared (except rows with a NaN logit, which these ops make invalid, as both exact CPU models of the classes specify, while FlashInfer's kernel can keep them valid); FlashInfer's truncated-draw kernel at revision e9d1911de can return other bytes under adverse scheduling, where these ops cannot (see [Guarantees and qualification](#guarantees-and-qualification)). Requires CuTe DSL 4.8.0 or newer; SM107 also requires a DSL bound to a CUDA 13.4 or newer compiler. Unsupported arguments, datatypes, shapes, devices, keys and buffers raise `BatchInvariantUnsupportedError` (a `ValueError` subclass), `ValueError`, `NotImplementedError` or `ImportError` before any kernel launches (see [Errors](#errors)). Nothing falls back. `batch_invariant=True` is required: any other value, the default included, raises. The ops are forward-only: there is no backward, and the outputs carry no `grad_fn`.

## Numerical contract

```text
per output row: a source row x_0 .. x_(N-1) of probs or logits (row indices[r] with an index gather) and the row's key
(seed, offset); 16-bit inputs are widened to FP32 exactly; every floating-point operation is FP32 rounded to nearest
even, except ex2 = ex2.approx.ftz.f32 and lg2 = lg2.approx.ftz.f32; integer operations wrap around (mod 2^32 or 2^64)

w_j   = x_j                                  probabilities: unnormalized weights, finite and not negative
      = ex2(z_j)                             logits: z_j = (x_j + (-m)) * c with softmax_forward's m and c
S     = sum_j w_j                            the lse.row sum tree (for logits: softmax_forward's s, bit for bit)
K     = mix64(seed ^ mix64(offset))          the row's 64-bit key; mix64 is SplitMix64's finalizer
w0    = word 0 of Philox4x32-10 on the counter (0, 0, 0, 0) under the key words (K mod 2^32, K >> 32)
u     = cvt(w0) * 2^-32 + 2^-33              cvt = cvt.rn.f32.u32; u lies in (0, 1]
t     = u * S
tok   = the first element in tree order with w_j > 0 and P_j >= t,
        else the last element in tree order with w_j > 0,
        and -1 unless 0 < S < inf
logp  = (z_tok + (-lg2(S))) * LN2            the drawn token's log-probability (logits ops)       LN2 = 0x3F317218

mix64(v): v = v + 0x9E3779B97F4A7C15; v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9;
          v = (v ^ (v >> 27)) * 0x94D049BB133111EB; return v ^ (v >> 31)
```

`w0` is the first value cuRAND's Philox4_32_10 generator returns after `curand_init(K, 0, 0, ...)` (multipliers `0xD2511F53` and `0xCD9E8D57`, key increments `0x9E3779B9` and `0xBB67AE85`, ten rounds), and `u` is `curand_uniform`'s conversion of it. The stream is named `stream.philox4x32-10.splitmix-key.v1`.

The sum `S` is the tree of [`softmax_forward`](/operations/sampling/batch_invariant_softmax#numerical-contract): element `i = 256 * b + 8 * l + k` belongs to block `b`, lane `l` and slot position `k`, each slot folds its elements in order from `+0`, each lane combines its slots over the padded block count `Kp` (`ceil(N / 256)` rounded up to a power of two) pairwise, and the 32 lane values combine pairwise. The draw reads its cumulative sums off the same tree, so it adds no reduction of its own:

1. **Tree order.** Element `i` has the tree position `(l * Kp + b) * 8 + k`: slot positions innermost, then the blocks of a lane, then the lanes, the order in which the tree combines. Elements at `i >= N` are absent and never drawn.
2. **Inclusive prefix.** `P_i = outer(l, b) + f_i`, where `f_i` is the running value of the slot's fold through element `i`, and `outer(l, b)` is the chain, from `+0` in ascending bit order, of one tree node per set bit of the slot's position: for each set bit `q` of `b`, the lane's pairwise node over blocks `((b >> q) - 1) * 2^q` to `(b >> q) * 2^q - 1`; then for each set bit `q` of `l`, the pairwise node over lanes `((l >> q) - 1) * 2^q` to `(l >> q) * 2^q - 1` (all blocks).
3. **Selection.** The token is the first element in tree order whose weight is positive and whose prefix reaches `t`. If no element does (possible only through rounding when `u` is close to 1), it is the last element in tree order with a positive weight. A row whose `S` is not a positive finite number draws `-1`.

The positivity condition is part of the rule: the prefixes are not monotone across slot boundaries (the last prefix of a slot and the `outer` of the next slot are different chains over the same nodes, equal in exact arithmetic and possibly one rounding apart), so without it a zero-weight element at the head of a slot could be the first crossing. A zero-weight element is never drawn. Up to these roundings, element `j` is drawn with probability `w_j / S`.

For logits the weights are `softmax_forward`'s `e_j`, so the logits ops draw from `softmax_forward(logits, temperature)`'s distribution without materializing it, and for a valid row `logp` is `log_probs_forward(logits, tok, temperature)` bit for bit. A row of logits with a NaN or a `+inf` logit, or a row of `-inf` logits, has a NaN `S` and draws `-1`. Probabilities must be finite and not negative: a NaN or an infinite weight makes `S` non-finite and the row draws `-1`; a negative weight is not detected by the two plain draws (it enters `S` and the prefixes and is never drawn) and makes the row invalid in the truncated draws (below).

### Kept sets

The five truncated ops and `log_probs_forward` with filters keep, per row, the elements `{j : w_j >= threshold}` for one threshold per row. The comparison is on the FP32 bit patterns of the weights (non-negative FP32 values order as their bit patterns), so a kept set is closed upward and ties at the cut are kept:

- **top-k**: `k <= 0` keeps nothing; `k >= N` keeps the whole row; otherwise the threshold is the `k`-th largest weight, found by radix selection over the bit patterns with exact integer counts.
- **top-p**: the masses are compared in a declared 44-bit fixed point. Each weight has the integer mass `q_j = trunc(w_j * (2^44 / S))` (`2^44 / S` and the product rounded to nearest even, then truncated to a saturating 64-bit integer; NaN reads 0), the target is `trunc(p * 2^44)`, and a set's mass is the exact integer sum of its `q_j`. The threshold is the largest positive weight whose kept set reaches the target. When the positive weights' mass does not reach the target, and whenever `p >= 1`, every positive weight is kept. A zero weight is never kept, a row without a positive weight keeps nothing, and a row whose `2^44 / S` overflows (`S` below about `2^-84`) keeps nothing.
- **min-p**: the threshold is `w_max * min_p`, with `w_max` the row's maximum tree over the weights (exactly 1 for logits, whose largest weight is `ex2(0)`). `min_p = 0` keeps the whole row and `min_p > 1` keeps nothing.
- **Order**: with both top-k and top-p, `filter_apply_order="top_k_first"` measures top-p against the top-k kept mass (the masked tree below), and `"joint"` measures both against the row's `S` and intersects the two sets. min-p, when given, applies last, against the row maximum. The effective threshold is the largest of the applied thresholds, so the kept set is the intersection of the filters' sets.

The kept mass `mass` is the `lse.row` sum tree over the kept weights, the dropped elements counting `+0`; with everything kept it is `S`. A truncated draw is the draw above over the masked weights with `S` replaced by `mass` (`t = u * mass`), so a dropped element is never drawn, and a row is valid exactly when `0 < mass < inf`: a row that keeps nothing, has no positive weight, or has a non-finite weight draws `-1`. The truncated draws also check the input domain on the way, without an extra pass: a negative probability (sign bit set and a nonzero magnitude) or a NaN probability or logit makes the row invalid in every filter set and order, and `-0.0` counts as a zero weight. FlashInfer e9d1911de's kernel differs on a row with a NaN logit: under a top-k cut that runs first, it can keep that row valid.

`top_k_top_p_from_logits_forward` returns two log-probabilities of the drawn token: `logp = (z_tok + (-lg2(S))) * LN2`, under the full distribution at the given temperature and never renormalized (the value `log_probs_forward` gives the token), and `kept_logp = (z_tok + (-lg2(mass))) * LN2`, under the kept set (the probability the token was drawn with). Both are NaN for an invalid row.

`log_probs_forward(logits, token_ids, temperature, top_k=..., top_p=..., min_p=..., filter_apply_order=...)` computes the same kept set and mass for each row and returns the given token's kept-set log-probability: `(z_t + (-lg2(mass))) * LN2` for a kept token, `-inf` for a token outside the kept set, and NaN for an id outside `[0, N)` or a row whose kept mass is not a positive finite number. For the token a truncated draw returned from a valid row, it equals that draw's `kept_logp` bit for bit.

## Usage

```python
import torch
import cudnn

V, M = 151936, 4
logits = torch.randn(M, V, device="cuda", dtype=torch.bfloat16)
temperature = torch.tensor([0.7, 1.0, 1.3, 0.9], device="cuda")    # FP32, one value per row
seed = torch.full((M,), 1234, dtype=torch.int64, device="cuda")    # one key per row: each request's seed ...
offset = torch.tensor([0, 17, 5, 42], device="cuda")               # ... and its position (int64)

tokens, logp = cudnn.ops.sampling.from_logits_forward(
    logits, batch_invariant=True, seed=seed, offset=offset, temperature=temperature, return_logprob=True
)  # int32 [4], FP32 [4]

# A trainer that re-scores the drawn tokens gets the sampler's log-probabilities bit for bit
rescored = cudnn.ops.sampling.log_probs_forward(logits, tokens, temperature, batch_invariant=True)["log_probs"]  # == logp

top_tokens, top_logp, kept_logp = cudnn.ops.sampling.top_k_top_p_from_logits_forward(
    logits, 50, 0.9, batch_invariant=True, seed=seed, offset=offset, temperature=temperature,
    return_logprob=True, return_kept_logprob=True,
)  # int32 [4], FP32 [4], FP32 [4]
kept = cudnn.ops.sampling.log_probs_forward(
    logits, top_tokens, temperature, batch_invariant=True, top_k=50, top_p=0.9
)["log_probs"]  # == kept_logp

# From probabilities, with the validity of each row
probs = cudnn.ops.sampling.softmax_forward(logits, temperature, batch_invariant=True, out_dtype=torch.float32)["probs"]
min_p_tokens, valid = cudnn.ops.sampling.min_p_from_probs_forward(
    probs, 0.05, batch_invariant=True, seed=seed, offset=offset, return_valid=True
)  # int32 [4], bool [4]
```

The draw of a request depends on its key alone, so the same request in another batch, at another position or next to other requests draws the same token:

```python
alone = cudnn.ops.sampling.from_logits_forward(
    logits[2:3], batch_invariant=True, seed=seed[2:3], offset=offset[2:3], temperature=temperature[2:3]
)["samples"]  # == tokens[2:3]
```

Caller-owned outputs are written in place and returned as given, and a warm call with per-row key tensors can be captured into a CUDA graph; refill the keys (and the inputs) in place between replays:

```python
out = torch.empty(M, dtype=torch.int32, device="cuda")
top_p = torch.full((M,), 0.9, device="cuda")   # FP32, one value per row
cudnn.ops.sampling.top_p_from_probs_forward(probs, top_p, batch_invariant=True, seed=seed, offset=offset, out=out)  # eager call first

graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    cudnn.ops.sampling.top_p_from_probs_forward(probs, top_p, batch_invariant=True, seed=seed, offset=offset, out=out)
offset += 1      # the next position of every request
graph.replay()   # draws with the new keys into out
```

A single row may also be keyed by a `torch.Generator`, which reserves the key the way FlashInfer's samplers do (see [Keys and generators](#keys-and-generators)):

```python
g = torch.Generator(device="cuda").manual_seed(7)
token = cudnn.ops.sampling.from_probs_forward(probs[:1], batch_invariant=True, generator=g)["samples"]  # int32 [1]
```

For a sampler and a trainer to agree bit for bit, both pass the same logits bits, temperature and filter values on the same GPU architecture, as for [`log_probs_forward`](/operations/sampling/batch_invariant_softmax#usage). `N` is part of the specification, so slice the padded rows of an lm_head output to the vocabulary first. A temperature of `0` in a tensor gives a NaN row, which draws `-1`: route greedy rows elsewhere.

## Parameters and return values

```python
from_probs_forward(probs, *, batch_invariant=False, indices=None, seed=None, offset=None, generator=None, return_valid=False, out=None, enable_pdl=None)
from_logits_forward(logits, *, batch_invariant=False, indices=None, seed=None, offset=None, generator=None, temperature=None, return_logprob=False, out=None, logprob_out=None, enable_pdl=None)
top_k_from_probs_forward(probs, top_k, *, batch_invariant=False, indices=None, seed=None, offset=None, generator=None, return_valid=False, out=None, enable_pdl=None)
top_p_from_probs_forward(probs, top_p, *, batch_invariant=False, indices=None, seed=None, offset=None, generator=None, return_valid=False, out=None, enable_pdl=None)
min_p_from_probs_forward(probs, min_p, *, batch_invariant=False, indices=None, seed=None, offset=None, generator=None, return_valid=False, out=None, enable_pdl=None)
top_k_top_p_from_probs_forward(probs, top_k, top_p, *, batch_invariant=False, filter_apply_order="top_k_first", indices=None, seed=None, offset=None, generator=None, return_valid=False, out=None, enable_pdl=None)
top_k_top_p_from_logits_forward(logits, top_k, top_p, *, batch_invariant=False, filter_apply_order="top_k_first", indices=None, seed=None, offset=None, generator=None, temperature=None, return_logprob=False, return_kept_logprob=False, out=None, logprob_out=None, kept_logprob_out=None, enable_pdl=None)
```

| Argument | Description |
| --- | --- |
| `probs` | BF16, FP16 or FP32 CUDA tensor of shape `(..., N)` with `0 < N < 2^31`: unnormalized weights, finite and not negative. The leading dimensions are the source rows (`Msrc` rows in total). |
| `logits` | BF16, FP16 or FP32 CUDA tensor of shape `(..., N)` with `0 < N < 2^31`, as for `softmax_forward`. |
| `top_k` | A Python integer in the `int32` range, or a tensor of one value (any shape) or of one value per input row (shape `(Msrc,)` or `input.shape[:-1]`; another shape raises `ValueError`): an integer tensor (one of another width is clamped to `[0, N]` before the conversion to `int32`) or, as FlashInfer accepts them, a floating-point tensor (truncated toward zero) or a bool tensor (`0` or `1`). |
| `top_p` | A Python number at least 0 that rounds to a finite FP32 number (it is rounded to FP32 on the host), or a tensor of the shapes `top_k` takes (converted to FP32; tensor values are not checked). |
| `min_p` | A Python number at least 0 that rounds to a finite FP32 number (it is rounded to FP32 on the host), or a tensor of the shapes `top_k` takes (converted to FP32; tensor values are not checked). |
| `batch_invariant` | Must be `True`. |
| `filter_apply_order` | `"top_k_first"` (top-p measured on the top-k kept mass) or `"joint"` (both on the whole row). |
| `indices` | Optional `int32` or `int64` tensor: output row `i` draws from source row `indices[i]`, and the outputs take its shape. An index outside `[0, Msrc)` makes its output row invalid. With `indices`, a filter tensor with one value per row has one value per source row and is read at `indices[i]`; `seed`, `offset` and `temperature` stay per output row. |
| `seed`, `offset` | The rows' keys: both Python integers in `[-2^63, 2^64)` (one from `2^63` up is read as a `uint64`), or both `int64` or `uint64` 1-D tensors on the input's device with one value or one value per output row (a `uint64` value is read by its bits). For more than one output row, at least one of them has one value per output row. See [Keys and generators](#keys-and-generators). |
| `generator` | Optional CUDA `torch.Generator` (default: the device's default CUDA generator) that reserves the key of a single output row when `seed` or `offset` is `None`. |
| `temperature` | Logits ops only: `None`, a positive Python number that rounds to a normal finite FP32 value, or an FP16, BF16, FP32 or FP64 tensor with one value per output row (shape `(M,)` or the output shape) or a single value, as for `softmax_forward`. |
| `return_valid` | Probabilities ops only: also return the validity of each output row. |
| `return_logprob` | Logits ops only: also return the drawn token's log-probability under the full distribution. |
| `return_kept_logprob` | `top_k_top_p_from_logits_forward` only: also return the drawn token's log-probability under the kept set. |
| `out` | Optional caller-owned buffer for the tokens, written in place and returned as given: `int32` of the output shape, or `int64` with `int64` indices. |
| `logprob_out`, `kept_logprob_out` | Optional caller-owned FP32 buffers of the output shape for the two log-probabilities; each implies its `return_*` flag. |
| `enable_pdl` | Programmatic dependent launch (PDL). `None` enables it on every supported GPU and `False` disables it; `CUDNN_FRONTEND_DISABLE_PDL=1` disables it for every call. PDL changes when the kernel may start, never what it computes. |

The output shape is `indices.shape` with `indices` and the input's leading shape (`input.shape[:-1]`) otherwise; `M` is the number of output rows. The output rows must fit one launch: its CTAs (one per output row or group of rows, times the CTAs of a row's cluster: up to 16) are at most CUDA's grid-X limit of `2^31 - 1`; more rows raise. Each op returns a `TupleDict` that unpacks in the order below and also indexes by name:

| Key | Present | Value |
| --- | --- | --- |
| `samples` | always | The drawn tokens: `int32`, or `int64` with `int64` indices; `-1` for an invalid row. |
| `logp` | `return_logprob=True` or `logprob_out` | FP32 log-probability of the drawn token under the full distribution at the temperature; NaN for an invalid row. |
| `kept_logp` | `return_kept_logprob=True` or `kept_logprob_out` | FP32 log-probability of the drawn token under the kept set; NaN for an invalid row. |
| `valid` | `return_valid=True` | `bool`, `samples != -1`. |

An empty batch (`M = 0`) returns outputs of these shapes without a launch.

`log_probs_forward` takes the filter keywords `top_k`, `top_p`, `min_p` and `filter_apply_order` with the meanings above, one token id per row, and returns the kept-set log-probabilities under the key `log_probs`; see [its page](/operations/sampling/batch_invariant_softmax#parameters-and-return-values).

## Keys and generators

- **One key per output row.** A row's token depends on its own `(seed, offset)` and nothing else of the call, so two rows with the same values and the same key draw the same token. A key shared by more than one output row (two Python integers, two one-value tensors, or a generator for more than one row) is refused with `ValueError`; with `M > 1` output rows, pass `seed` and `offset` as tensors, at least one of them with `M` values. With `indices`, the keys are per output row, not per source row.
- **Generator.** Without both `seed` and `offset`, a single output row is keyed by a reservation from `generator` (the device's default CUDA generator when it is `None`): the key is the generator's seed (`initial_seed()`) and its current offset (`get_offset()`), and the generator's offset then advances by FlashInfer's per-call increment rounded up to a multiple of 4 (`M` for `from_probs_forward`, `M * N` for `from_logits_forward`, `32 * M` for top-k, top-p and top-k with top-p, `M` for min-p), so a generator advances alike under either library. A `seed` or an `offset` given alone is ignored in that case. With more than one output row, with a generator that is not a CUDA `torch.Generator`, or with a filter value that is refused, the call is refused before the generator advances. A call that raises after its key was reserved (a bad temperature, vocabulary or `out`) has advanced the generator, as FlashInfer's samplers do. Passing the reserved pair back as `seed` and `offset` draws the same token.
- **CUDA graphs.** A call whose key would come from a generator raises `ValueError` while the stream is capturing, before the generator advances, because the captured graph would replay one fixed key and draw the same tokens on every replay. Pass per-row `seed` and `offset` tensors instead; the kernel reads them at every replay.
- **Draw index.** Every op reads block 0 of the row's stream: a new token needs a new key, for example the next `offset` of the request.

## Inputs, copies and caller-owned outputs

The ops read their inputs in place when they are in the kernel's form and copy them otherwise. A copy changes where the values live, never the values or the output bytes:

- **Probabilities and logits.** As for `softmax_forward`: rows with unit stride along the vocabulary whose start addresses are aligned to the kernel's vector loads are read in place, including the `[..., :N]` view of a wider padded tensor; rows that start at 16-byte aligned addresses qualify at every vocabulary. Rows that cannot be viewed as `(Msrc, N)` with unit stride, or whose base address or row stride is not aligned, are copied first. Pass contiguous, 16-byte aligned rows to avoid the copy.
- **Indices.** Indices on any device are accepted; indices that are not a contiguous `int64` tensor on the input's device are converted to one. Pass that form to avoid the copy.
- **Keys.** `int64` or `uint64` tensors of shape `(M,)`, contiguous and on the input's device, are read in place. A one-value tensor is broadcast into a new `(M,)` tensor, and Python integers (one output row) are written into a new tensor on every call. Pass two `(M,)` tensors to avoid both.
- **Filters.** A Python number becomes a per-row tensor that is filled once per value, device and row count and then reused while it is among the 1024 most recently used, so a steady workload allocates none (inside a CUDA-graph capture the call fills its own tensor into the graph). A tensor that is not already the kernel's form (`int32` for `top_k`, FP32 for `top_p` and `min_p`, shape `(M,)`, contiguous, on the input's device) is converted, and an integer `top_k` tensor of another width is clamped to `[0, N]` first. With `indices`, a per-row filter tensor is gathered to the output rows. Pass `(M,)` tensors of the kernel's dtype on the device, and no gather, to avoid the copies.
- **Temperature.** As for `softmax_forward`: a contiguous FP32 `(M,)` tensor on the input's device is read in place and any other tensor form is converted; a Python number is applied on the host and must round to a positive normal finite FP32 number. Tensor values are not validated on the device; every value, after rounding to FP32, must be a positive normal finite number, and a `0` gives a NaN row.
- **Tokens.** The kernel writes `int32` tokens. With `int64` indices and no `out`, the tokens are converted to `int64` after the launch; an `int64` `out` (with `int64` indices) is filled by a copy from the `int32` tokens. Pass `int32` indices or an `int32` `out` to avoid the conversion. `valid` is computed from the tokens only when it is requested. The kernels write no other per-row output (no validity word and no kept mass), so a call allocates no output it does not return.
- **Negative views.** Probabilities, logits, indices, keys, filter tensors, a temperature tensor or token ids that carry PyTorch's negative bit are read by their logical values, through a copy.

`out`, `logprob_out` and `kept_logprob_out` are caller-owned buffers, written in place and returned as given inside the `TupleDict`, so a step allocates no output and a captured CUDA graph replays into them. A buffer must be on the input's device, have exactly the output dtype and shape, be contiguous and be aligned to its element size; one that does not fit raises `ValueError` and is never replaced by a copy. An output may not overlap another output or an input (the probabilities or logits, the indices, the temperature, the filters or the keys). Inputs are checked as passed, before any conversion copies them: a one-value key tensor that the call broadcasts, or a negative view that it reads through a copy, raises too when it overlaps an output. A buffer that requires grad or an inference tensor outside `torch.inference_mode()` raises `ValueError`, because the kernel writes outside autograd, and so does a negative view, whose stored values are the negated logical ones. A write into an accepted buffer advances its autograd version counter, as an in-place PyTorch operation does, so a backward pass that saved the buffer raises PyTorch's in-place error. Without the buffers the ops allocate their outputs with PyTorch's allocator.

### Vocabulary limits

The plain draws serve every vocabulary up to `2^21`; a longer row is served when a kernel configuration keeps at most 512 elements per thread, and raises otherwise (FP32 rows longer than `2^21` raise). The truncated draws and `log_probs_forward` with filters stage the row in shared memory across a cluster of up to 16 CTAs, which serves 16-bit rows up to `N = 2^20` and FP32 rows up to `N = 2^19`; a longer row raises.

## Streams, CUDA graphs and PDL

- The kernel runs on the current PyTorch stream of the input's device and is compiled for that device's architecture, whichever device is current. On a host whose CUDA device 0 has another architecture, the CuTe DSL builds for device 0 unless `CUTE_DSL_ARCH` names the GPU's target: set it (for example `CUTE_DSL_ARCH=sm_100a`), or the call raises `NotImplementedError`.
- With every tensor argument on the input's device, the host path reads nothing back from the device and never synchronizes, so a warm call can be captured into a CUDA graph; a CPU tensor (indices, filter values, a temperature or token ids) is copied with a synchronizing host-to-device copy. Run one eager call with the shapes you capture first: the first call of a kernel configuration compiles it, and the configuration depends on the row count and the SM count. Keep every tensor argument on the input's device while capturing, and pass the keys as per-row tensors (a generator call is refused during capture, see [Keys and generators](#keys-and-generators)). Python-number filters and temperatures, and Python-integer keys, stay fixed in the graph; pass per-row tensors to change them between replays.
- Under capture, the outputs and copies the ops allocate come from the graph's private memory pool.

## Errors

The checks run in the order of the table, so the first failing condition decides the error (an `int64` `out` is checked together with the keys):

| Condition | Raises |
| --- | --- |
| `batch_invariant` is not `True` | `BatchInvariantUnsupportedError` |
| `filter_apply_order` other than `"top_k_first"` and `"joint"`, a `top_k` or `top_p` that is `None` in the two ops that take both | `ValueError` |
| An input on a non-CUDA device | `BatchInvariantUnsupportedError` |
| A GPU other than SM100, SM103 or SM107 | `NotImplementedError` |
| A CuTe DSL below 4.8.0 or without the GPU's target, or on SM107 a DSL bound to a compiler below CUDA 13.4 | `ImportError` naming the version |
| A supported GPU the CuTe DSL does not build for in this process: CUDA device 0 has another architecture and `CUTE_DSL_ARCH` does not name the GPU's target | `NotImplementedError` naming the device |
| An input dtype other than BF16, FP16 and FP32, an input of rank 0, a vocabulary `N` outside `0 < N < 2^31`, indices of a dtype other than `int32` and `int64` | `BatchInvariantUnsupportedError` |
| A filter value that is neither a tensor nor a real number (a string or a bool, for example), a filter tensor with `indices` that does not have one value per source row, a `top_k` outside the `int32` range, a `top_p` or `min_p` that is not a number at least 0 that rounds to a finite FP32 number (an integer beyond the float range included), a filter tensor of the wrong shape | `ValueError` |
| A key shared by more than one output row (`seed` or `offset` missing, or neither with one value per row), a key left to a generator during CUDA-graph capture or to a generator that is not a CUDA `torch.Generator`, `seed` and `offset` not both tensors or both integers (a bool is not one), an integer key outside `[-2^63, 2^64)`, a key tensor of another device, dtype, rank or length | `ValueError` |
| An output that overlaps another output or an input as passed (the keys, the indices, a filter or temperature tensor included) | `ValueError` |
| A vocabulary beyond the [limits](#vocabulary-limits), more output rows than one launch covers (CUDA's grid-X limit of `2^31 - 1` CTAs) | `BatchInvariantUnsupportedError` |
| A temperature tensor of a dtype other than FP16, BF16, FP32 and FP64 | `BatchInvariantUnsupportedError` |
| A temperature that is neither a tensor nor a real number (a string or a bool, for example), a Python temperature that does not round to a positive normal finite FP32 number, a temperature tensor of the wrong shape | `ValueError` |
| An `out`, `logprob_out` or `kept_logprob_out` buffer that does not fit, requires grad, is an inference tensor outside `torch.inference_mode()` or is a negative view | `ValueError` |

`BatchInvariantUnsupportedError` subclasses `ValueError`, so `except ValueError` catches every input error; it is importable from `cudnn.sampling.batch_invariant`. Each message names the class (`sample.icdf.v1`, `sample.icdf.v1+support.row.v1` for the truncated draws, or `lse.row` for a temperature the row class's rules refuse) or the argument, and the limit.

## Guarantees and qualification

On a given GPU architecture and software stack, an output row with identical values, vocabulary size, key, filter values, temperature and datatypes gives identical tokens, validity and log-probabilities alone or in any batch, at any position, next to any neighbors, under every kernel configuration and SM count, with or without PDL, and across repeated launches and CUDA-graph replays. The hardware approximations `ex2` and `lg2` are defined per architecture, so the bytes are specified per architecture.

The fingerprint names the numerical specification. `fingerprint(op, **dims)` and `class_name(op)` in `cudnn.sampling.batch_invariant` take the op's name without the `_forward` suffix (for example `"top_k_sampling_from_probs"`) and its dimensions: the vocabulary size `N` and the input `dtype`, and where the op has them `temperature` (whether a temperature enters the scale) and `filter_apply_order`; `fingerprint("log_probs", ...)` also takes the filter keywords. A draw's fingerprint `sample-icdf-<16 hexadecimal digits>` hashes the sum tree, the threshold, the prefixes, the selection rule and the stream; a truncated draw's receipt joins it with the kept-set class's `support-row-<16 hexadecimal digits>`, which hashes the filter set and order, the fixed point, the selection rules and the tree the mass is read from. The batch, the configuration, the SM count and the filter values do not enter them. The fingerprints equal FlashInfer's for the same op and dimensions:

```python
import torch
from cudnn.sampling.batch_invariant import class_name, fingerprint

class_name("sampling_from_probs")                                     # "sample.icdf.v1"
fingerprint("sampling_from_probs", N=300, dtype=torch.bfloat16)       # "sample-icdf-99fad83ed63e5247"
fingerprint("top_k_sampling_from_probs", N=1000, dtype=torch.bfloat16)
# "sample-icdf-f2947e7df54776f2+support-row-0ee75ed8feeed558"
```

A Lean 4 model in `test/python/sampling/cutedsl/lean/` states the integer stream and decides its published known-answer vectors (`kat_zero`, `kat_ones`, `kat_pi`, `mix64_zero`, `mix64_golden`, `mix64_two_golden`), that two adjacent offsets of one seed give different keys on a sample (`keys_differ_sample`) and that the key has no slot term (`key_slot_free`); proves that the logits draw's total is the row class's sum (`total_logits_eq_specSum`) and that the model's selection rule draws only a present element of positive weight within the vocabulary (`select_pos`, `select_present`, `select_lt`, `select_restrict`); and proves of the kept sets that, for `0 < k < N`, top-k keeps at least `k` and is the smallest such upward-closed set (`topK_keeps`, `topK_maximal`, `topK_drop`), that top-p reaches its target with the largest such cut, keeps every positive weight when the target is out of reach and never keeps a zero weight (`topP_reaches`, `topP_maximal`, `topP_fallback`, `topP_positive`, `topP_none`), that the effective threshold intersects the filters (`cut_inter`), and, for every placement that satisfies the model's hypotheses `PlacementOK` and `CoordsOK` (the single-CTA and cluster families do: `placement_ok`, `placementCluster_ok`), that the masked tree computes the kept mass (`mass_invariance`) and that the kept-set log-probability inherits it (`keptLogp_invariance`); keeping everything gives the draw's total and its log-probability (`massTree_all`, `keptLogp_all`). Generated cases tie the draw's total, threshold and prefixes, the top-k and top-p thresholds of sample rows and the stream's blocks to the Python specification. The kernels, the stream on the device, the two hardware approximations, shared-memory reuse and CUDA-graph behavior are verified independently by the L0/L1 test suite in `test/python/sampling/cutedsl/`, which compares raw bytes against exact CPU models of the classes and against FlashInfer. Device qualification is tracked in the [determinism support matrix](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).

The kernels in `python/cudnn/sampling/batch_invariant/` adapt FlashInfer's `flashinfer/batch_invariant/sampling/`; see [LICENSING.md](../../../LICENSING.md). They give the bytes of FlashInfer e9d1911de on every case compared (except rows with a NaN logit, which they make invalid, as both exact CPU models of the classes specify, while FlashInfer's kernel can keep them valid), and they also close shared-memory write-after-read races that FlashInfer's truncated-draw kernel has at that revision: after the top-k selection, a warp (on a cluster, a CTA) can still be reading the selection's count, its candidate list or its first histogram when the next step of the launch clears or reuses that storage. These ops' kernels put a barrier between those reads and the rewrite (a cluster barrier where other CTAs read), so their bytes do not depend on the scheduling; FlashInfer's kernel can return other tokens and kept masses under adverse scheduling.
