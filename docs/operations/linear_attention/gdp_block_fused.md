# Fused GDP Block (`GdpBlockFused`)

**Experimental.** `cudnn.GdpBlockFused` (also `cudnn.linear_attention.frost.GdpBlockFused`) runs the linear-attention block around the gated delta product (GDP) recurrence as one direct-call entry: the causal convolution and SiLU of the q, k and v rows, the L2 norm of q and k, the gate and beta activations, the `call_invariant` recurrence of [`gated_delta_product`](../LinearAttention.md) on `open_chunk` slots, and the gated RMS norm of the output. It serves SM100-class parts (compute capability 10.x) with CuTe DSL 4.8.0 or later. A call on slots is forward only; the stateless call has a backward.

The entry is batch invariant and call invariant, and has no other mode. A token's output bytes depend on its own sequence's rows up to that token and on the parameters. They do not depend on the other sequences of the call, and they do not depend on how the sequence is cut into calls: a prefill, a chunked prefill and one-token decode calls of the same sequence return the same bytes. One entry serves all of them; a call in which every sequence holds one token is a decode step, any other is a prefill.

## What a call computes

With `H = heads`, a token is one row of `x`:

```
x[T, 772 H] bf16 = [ z: 64 H | v in: 3 x 64 H | k in: 3 x 128 H | q in: 128 H | b: 3 H | a: H ]

v, k, q  = silu(causal_conv4(v in, k in, q in))            k and q rows L2-normalized (epsilon 1e-6)
beta     = sigmoid(b)                                       gate = exp(-exp(A_log) softplus(a + dt_bias))
o        = gated_delta_product(q, k, v, gate, beta, ...)    three Householder rows per token, K = 128, V = 64
out[T, 64 H] bf16 = rms_norm(o silu(z), epsilon 1e-5) norm_weight
```

The gate's softplus is `log(1 + e^x)` in fp32 with `x = a + dt_bias`; above 20 it is `x`, and where `1 + e^x` rounds to one (below about -16.6) it is `e^x`, so such an input still decays under a large `exp(A_log)`. Between about -16.6 and -12 the sum is rounded to a few units of 2^-23, so the softplus there is accurate to that step only (within a factor of two just above -16.6, within 1 % at -12). Bytes equal those of the implementation this block is based on, which uses `log(1 + e^x)` throughout, wherever that form is not zero.

The convolution is depthwise over the 704 H channels of `v in`, `k in` and `q in`, causal, four taps wide, and reads the three rows in front of a token from the call or, at the start of a call, from the sequence's slot.

## Usage

```python
import torch
import cudnn
from cudnn.linear_attention import gated_delta_product_open_chunk_size

H, n_slots, dev = 24, 8, "cuda"
block = cudnn.GdpBlockFused(dev, H)            # batch_invariant=True, call_invariant=True

# the layer's parameters
conv_weight = torch.randn(704 * H, 4, device=dev).to(torch.bfloat16)
A_log, dt_bias = torch.zeros(H, device=dev), torch.zeros(H, device=dev)
norm_weight = torch.ones(64 * H, dtype=torch.bfloat16, device=dev)

# the slot pool: one row of each buffer per live sequence
state = torch.zeros(n_slots, H, 64, 128, device=dev)
open_chunk = torch.zeros(n_slots, gated_delta_product_open_chunk_size(H), dtype=torch.uint8, device=dev)
conv_state = torch.zeros(n_slots, 3, 704 * H, dtype=torch.bfloat16, device=dev)
slots = dict(state=state, open_chunk=open_chunk, conv_state=conv_state)


def call(x, lens, slot_ids, positions):
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)
    out = torch.empty(x.shape[0], 64 * H, dtype=torch.bfloat16, device=dev)
    return block(
        x, cu, conv_weight, A_log, dt_bias, norm_weight, **slots,
        state_indices=torch.tensor(slot_ids, dtype=torch.int32, device=dev),
        positions=torch.tensor(positions, dtype=torch.int64, device=dev), out=out,
    )


x = (torch.randn(150, 772 * H, device=dev) * 0.5).to(torch.bfloat16)
whole = call(x, [150], [0], [0])                         # prefill of 150 tokens in slot 0
head = call(x[:100], [100], [1], [0])                    # the same sequence in slot 1: 100 tokens,
tail = torch.cat([call(x[t : t + 1], [1], [1], [t]) for t in range(100, 150)])   # then one token per call
assert torch.equal(torch.cat([head, tail]).view(torch.int16), whole.view(torch.int16))
```

## Stateless call (training)

Without the five slot operands the call is stateless: every sequence of the call is whole and starts from a zero state, nothing is kept between calls, and `out` may be left out (the call allocates it). A token's bytes are those of the calls on slots, so a trainer that recomputes a sampled sequence gets the bytes the prefill and decode calls returned for it.

```python
out = block(x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight)        # whole sequences, no slots
```

With grad enabled and an operand that requires grad, the stateless call returns the same bytes and a backward for `x`, `conv_weight`, `A_log`, `dt_bias` and `norm_weight`. The gradients are those of the block written in fp32 torch around the default `gated_delta_product` (`torch_block` in `python/cudnn/linear_attention/frost/gdp_block_fused.py`), evaluated by that model: the forward values are the kernels', the gradients are taken through arithmetic that rounds differently. The backward runs that model's forward again, reads `cu_seqlens` on the host, and keeps `x` and the parameters alive until then. It is differentiable once: `create_graph=True` is declined, as are an `out` that requires grad, an `out` that is an inference tensor outside inference mode, an `out` that is a view autograd cannot write through (made under `torch.no_grad()`, or by `split`, `chunk` or `unbind`; its rows may then hold the output) and the backward of a call whose offsets were refused. A call on slots stays forward only.

### Saved intermediate rows (`saved=`)

A stateless call takes `saved=`, a caller-owned `GdpBlockSaved` record of six buffers, and the same kernels write the call's intermediate rows into them in place of the buffers the call would allocate: no extra launch, no copy, and `out` keeps its bytes. The record is what a backward the caller runs needs from the forward; the block ships no backward kernel of its own.

```python
from cudnn.linear_attention.frost import GdpBlockSaved

saved = GdpBlockSaved(**{name: torch.empty(shape, dtype=dtype, device=device) for name, (shape, dtype) in block.saved_shapes(x.shape[0]).items()})
out = block(x, cu_seqlens, conv_weight, A_log, dt_bias, norm_weight, saved=saved)
```

| Field | Shape | Dtype | Rows | Bytes per token and head |
| --- | --- | --- | --- | --- |
| `q` | `[T, H, 128]` | bf16 | the query of each token, after the convolution, SiLU and L2 normalization | 256 |
| `k` | `[3T, H, 128]` | bf16 | the keys, three per token in step order, normalized | 768 |
| `v` | `[3T, H, 64]` | bf16 | the values, three per token | 384 |
| `gate` | `[T, H]` | fp32 | the decay `exp(-exp(A_log) softplus(a + dt_bias))` of each token | 4 |
| `beta` | `[3T, H]` | fp32 | the write strengths `sigmoid(b)`, three per token | 12 |
| `core` | `[T, H, 64]` | bf16 | the recurrence's output, in front of the SiLU gate and the RMS norm | 128 |

That is 1552 bytes per token and head (about 36 KiB per token at 24 heads). `q`, `k`, `v`, `gate` and `beta` are the operands the recurrence read, the ones `gated_delta_product`'s backward takes beside `cu_seqlens` and the output gradient; `core` is what the recurrence returned, which the backward of the gated norm behind it needs. The fields are append-only. Every buffer is contiguous, starts at a 16-byte aligned address, lives on the entry's device and overlaps no operand, no other field and not `out`; each of these, a wrong shape or dtype, a field that requires grad while grad is enabled and a field with the lazy negative bit is a typed decline naming the field, on first and on replayed calls. The call bumps the autograd version of each buffer it writes (a call with grad does so in front of the versions autograd keeps of its inputs, so a field may be a view of the tensor an input is a view of); a call declined in front of its first launch bumps none. A call whose offsets are refused leaves NaN rows in `out` and unspecified rows in the record. Not saved: the recurrence's states (the `call_invariant` forward emits no checkpoints) and the convolution output in front of the SiLU. A call on slots declines `saved`.

A stateless call launches `pre` with the offsets check as its only restart work, the op's `call_invariant` forward without slots, and `post` without its state blocks. A sequence may have any length there and runs as one work item per head.

## Span call (context parallelism)

A call with `open_piece` is a span call: every sequence of the call is a run of a longer sequence's tokens that starts at token `positions[i]` of it, a multiple of 64, as one rank of a context-parallel run holds it. The carry is one row per sequence of the call in three caller-owned buffers, read at the span's start (not at position 0) and updated in place at its end: `state` (fp32 `[sequences, heads, 64, 128]`, the state at the span's last 64-token boundary), `conv_state` (`[sequences, 3, conv_channels]`, the last three input rows) and `open_piece` (fp32 `[sequences, heads, 256, 128]`, the open piece of a sequence past token 8192; see [Linear Attention](../LinearAttention.md), span calls). These are the bytes a slot's `state` row, `conv_state` row and long region hold after a prefill of the same tokens. Spans cut at multiples of 64 and run in order, each from the rows the span in front of it left, return the bytes of the stateless call over the whole sequences. A sequence's last span may end at any token.

```python
state = torch.zeros(1, heads, 64, 128, device="cuda")
conv_state = torch.zeros(1, 3, block.conv_channels, dtype=torch.bfloat16, device="cuda")
open_piece = torch.zeros(1, heads, 256, 128, device="cuda")
for start, end in ((0, 8192), (8192, 16384), (16384, tokens)):  # one rank after the other
    position = torch.tensor([start], dtype=torch.int64, device="cuda")
    cu = torch.tensor([0, end - start], dtype=torch.int32, device="cuda")
    out[start:end] = block(x[start:end], cu, conv_weight, A_log, dt_bias, norm_weight, state=state, conv_state=conv_state, positions=position, open_piece=open_piece)
```

Between ranks the three rows are what one rank sends to the next. A span call takes neither `open_chunk` nor `state_indices`, takes `saved=` as the stateless call does (the record's rows are the stateless call's rows of the same tokens), and is forward only: an operand that requires grad is declined, and the backward of a context-parallel run is the caller's, per rank, from the saved rows and the handed state. It launches `pre` and `post` as a call on slots does, with the sequences of the call as the slots, and the op's span call between them. A position that is no multiple of 64, negative or past the token range gives that sequence NaN rows.

## Operands

| Operand | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `x` | `[tokens, 772 H]` | bf16 | Packed rows of every sequence of the call, at least one token. Unit-stride rows that start a multiple of 16 bytes apart; 16-byte aligned. |
| `cu_seqlens` | `[sequences + 1]` | int32 or int64 | Prefix sums of the sequence lengths; must partition the call's tokens (see below). |
| `conv_weight` | `[704 H, 4]` or `[704 H, 1, 4]` | bf16 | Channel order of `x`'s convolution columns (v, k, q). |
| `A_log`, `dt_bias` | `[H]` | fp32 | Gate parameters. |
| `norm_weight` | `[64 H]` | bf16 | Output norm weight. |
| `state` | `[n_slots, H, 64, 128]` | fp32 | The recurrence's state pool. Written. |
| `open_chunk` | `[n_slots, gated_delta_product_open_chunk_size(H)]` | uint8 | The recurrence's slot buffer. Written. |
| `conv_state` | `[n_slots, 3, 704 H]` | bf16 | The sequence's last three convolution input rows: the row of token `t` of the sequence lies at index `t % 3`, and an index that holds no row of the last three (a sequence shorter than three tokens) is unspecified and never read. Written. |
| `state_indices` | `[sequences]` | int32 or int64 | The slot of each sequence. |
| `positions` | `[sequences]` | int32 or int64 | The tokens each sequence has consumed before this call. |
| `out` | `[tokens, 64 H]` | bf16 | Written and returned. |
| `saved` | a `GdpBlockSaved` | | Optional, a stateless call or a span call: caller-owned buffers the call writes its intermediate rows into (see above). |
| `open_piece` | `[sequences, heads, 256, 128]` | fp32 | Optional: makes the call a span call (see above); `state`, `conv_state` and `positions` then hold one row per sequence of the call. Updated in place. |

`state`, `open_chunk`, `conv_state`, `state_indices`, `positions` and `out` are keyword arguments; a call passes all five slot operands or none of them (the stateless call). Every operand is a tensor on the entry's device, and `cu_seqlens`, `state_indices` and `positions` are read on the device: no forward reads a device value on the host.

## Slots

A slot is one row of the three caller-owned buffers `state`, `open_chunk` and `conv_state`. The first two are the slot buffers of `gated_delta_product(..., call_invariant=True, state_indices=..., open_chunk=..., positions=...)`, with that op's layout. A sequence should stay with one of the two: the op does not maintain `conv_state`, so a sequence advanced through the op alone leaves the block's convolution rows behind.

`positions[i]` is the number of tokens sequence `i` has consumed. At position 0 the sequence starts from a zero state and whatever its slot held is ignored. This differs from the op in one point: the block zeroes the slot's `state` row at position 0, where the op takes that row as the caller's initial state.

The recurrence's guards apply to the block's output. A position that does not match the one the slot holds, a slot outside the pool, and a slot that two sequences of one call name give NaN rows of `out` for that sequence and leave the slot refused until a call at position 0. The other sequences of the call are not affected.

`cu_seqlens` is read on the device, so the host does not check it. The block's first kernel does: when the offsets do not partition the call's rows (they must start at 0, be sorted and end at the row count), the call is refused on the device. Every row of `out` is NaN, no sequence consumes a row and nothing is read or written outside the operands. A slot named at its own position keeps every byte, so its sequence can go on with a later call. The positions of the call are still applied as for a call of empty sequences: a sequence at position 0 restarts its slot, and a wrong position or a slot named twice leaves that slot refused until a call at position 0.

A call bumps the autograd version of `out`, `state`, `open_chunk` and `conv_state` (inference tensors have none), also when the C++ launcher replays the call, so the backward of a graph that saved one of them before the call raises instead of reading the new bytes. A call declined in front of its first launch writes nothing and bumps nothing. The replay of a captured CUDA graph runs no Python and bumps nothing.

No slot is written before the host checks of the block and of the recurrence's slot operands pass, so a call that one of these checks refuses leaves `state`, `open_chunk` and `conv_state` as they were.

## How a call runs

A call on slots launches three stages on torch's current stream of the entry's device:

1. `pre` (`python/cudnn/linear_attention/frost/kernel/gdp_block_f16.py`), one launch of two kinds of thread blocks: the prep blocks (convolution, SiLU, the L2 norm of q and k, gate and beta, written as the recurrence's operands) and the restart blocks, which zero the `state` row of every sequence at position 0 and check the offsets;
2. the recurrence, the slot forward of `gated_delta_product` served by `gdp_step_frost`;
3. `post`, again one launch of two kinds of thread blocks: the norm blocks, which write `out`, and the state blocks, which store each sequence's last three convolution input rows in its slot (a one-token call writes one row and moves none).

The six operand tensors between the stages and the recurrence's own output and workspace are allocated per call through torch.

On a long call a prep thread walks a run of up to eight consecutive rows and keeps the three rows in front in registers. The run length is a function of the call's token count alone, and the output bytes are the same for every run length.

The whole call is one function of the [C++ launcher](../../utilities/cpp_launcher.md). Once a signature (every operand's dtype, shape, strides and device, and the head count) has been called a few times, its later calls allocate and launch from C++ and skip the entry's Python, the checks included. A call whose operands are less aligned or overlap differently than the recorded one runs the Python again. A decode call can be captured in a CUDA graph and replayed at later positions.

`GdpBlockFused.compile(...)` takes the operands of a call, runs the checks and compiles the block's two launches without launching anything or writing an operand. The recurrence compiles on the first call of a shape, as the op does.

## Limits and declines

Every decline is typed and names the operand.

- `NotImplementedError`: a head count that is odd or outside 2 to 80; a part outside compute capability 10.x; operands off a CUDA device; a CuTe DSL older than 4.8.0 or missing; an operand of a call on slots that requires grad outside `torch.no_grad()` (also on a call replayed from C++); an operand with torch's lazy negative bit (`Tensor.is_neg()`, also on a replayed call: the kernels read the stored bytes); a CuTe DSL whose compiler cannot target the part; `batch_invariant` or `call_invariant` other than `True`.
- `TypeError`: an operand that is not a tensor, one of another dtype than the table's, or a call with some of the five slot operands and not the others.
- `ValueError`: a shape, stride, alignment or device other than the table's, a slot pool without a slot, a written buffer (`out`, `conv_state`, `state`, `open_chunk`) that shares bytes with another operand, and the backward of a stateless call whose offsets did not partition its rows.

A call holds at most `(2^31 - 1) // (384 H)` tokens (233016 at 24 heads): the block addresses its k rows by element in 31 bits, and a larger call raises `ValueError`. The recurrence's limits hold: a call holds 1 to 4096 sequences, and a sequence over a slot holds at most 8192 tokens in `open_chunk` rows of the default size. With rows of `gated_delta_product_open_chunk_size(H, long_sequences=True)` (131072 bytes per head larger) a sequence may pass 8192 tokens, as it may in the stateless call: the recurrence then cuts it by the fixed schedule of `call_invariant` (a boundary at token 8192, then every 2048 tokens up to 32768, then every 8192), and prefill, chunked prefill and decode across those boundaries still return the same bytes.

Not served: the backward of a call on slots, an output mask, a quantized output, and speculative (multi-token verify) windows.

## Determinism

See the [determinism status page](../determinism.md) for the status row and the [qualification record](../../../test/python/determinism_goldens/README.md#fused-gdp-block-2026-12-14) for the tests and the devices they ran on. SM100, SM103 and SM107 are verified on compute capability 10.0, 10.3 and 10.7.
