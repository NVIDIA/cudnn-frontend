# Fused GDP Block (`GdpBlockFused`)

**Experimental.** `cudnn.GdpBlockFused` (also `cudnn.linear_attention.frost.GdpBlockFused`) runs the linear-attention block around the gated delta product (GDP) recurrence as one direct-call entry: the causal convolution and SiLU of the q, k and v rows, the L2 norm of q and k, the gate and beta activations, the `call_invariant` recurrence of [`gated_delta_product`](../LinearAttention.md) on `open_chunk` slots, and the gated RMS norm of the output. It serves SM100-class parts (compute capability 10.x) with CuTe DSL 4.8.0 or later. A call on slots is forward only; the stateless call has a backward.

The entry is batch invariant and call invariant, and has no other mode. A token's output bytes depend on its own sequence's rows up to that token and on the parameters. They do not depend on the other sequences of the call, and they do not depend on how the sequence is cut into calls: a prefill, a chunked prefill and one-token decode calls of the same sequence return the same bytes. One entry serves all of them; a call in which every sequence holds one token is a decode step, any other is a prefill. A call with `num_accepted_tokens` is a window call of speculative decoding: the tokens it keeps have the same bytes again.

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

## Window calls (speculative decoding)

A window call brings each sequence its next token and draft tokens behind it, and returns `out` for all of them. The sequence's next window call says how many of those tokens the verifier kept: `num_accepted_tokens[i]`, an int32 count per sequence as in the fused GDN verify step (`GdnVerifyFused`), the window's first token included, so at least 1. That call starts at the window's position plus the count, drops what the slot holds behind that position and runs its own tokens from there. Where nothing is dropped the count is the window's token count, and 1 serves as well: a call that starts at the count the slot holds drops nothing. Behind a call without `num_accepted_tokens` (a prefill, a decode step) the count is 1 and the position the count the slot holds: such a call ends what the window in front of it may be counted from. There is no separate rollback call, and a kept token's bytes are those of every other cut of the sequence.

```python
from cudnn.linear_attention import gated_delta_product_window_limit

# slots whose conv_state holds the inputs of up to five drafts: 3 + 5 rows
wide = dict(
    state=torch.zeros_like(state), open_chunk=torch.zeros_like(open_chunk),
    conv_state=torch.zeros(n_slots, block.conv_state_rows(5), 704 * H, dtype=torch.bfloat16, device=dev),
)


def run(rows, slot, position, kept=None):
    cu = torch.tensor([0, rows.shape[0]], dtype=torch.int32, device=dev)
    out = torch.empty(rows.shape[0], 64 * H, dtype=torch.bfloat16, device=dev)
    counts = {} if kept is None else {"num_accepted_tokens": torch.tensor([kept], dtype=torch.int32, device=dev)}
    return block(
        rows, cu, conv_weight, A_log, dt_bias, norm_weight, **wide,
        state_indices=torch.tensor([slot], dtype=torch.int32, device=dev),
        positions=torch.tensor([position], dtype=torch.int64, device=dev), out=out, **counts,
    )


wrong = (torch.randn(5, 772 * H, device=dev) * 0.5).to(torch.bfloat16)     # drafts the verifier rejects
assert gated_delta_product_window_limit(100) == 27                          # tokens a window at position 100 may hold
head = run(x[:100], 0, 0)                                                   # a prefill
a = run(torch.cat([x[100:103], wrong[:3]]), 0, 100, kept=1)                 # token 100 and five drafts; two are right
b = run(torch.cat([x[103:104], wrong[3:]]), 0, 103, kept=3)                 # three tokens of that window stay
c = run(x[104:150], 0, 104, kept=1)                                         # one stays; the rest as a prefill
d = run(x[149:150], 0, 149, kept=45)                                        # 45 of its 46 tokens stay: token 149 again
assert torch.equal(torch.cat([head, a[:3], b[:1], c]).view(torch.int16), whole.view(torch.int16))
assert torch.equal(d.view(torch.int16), whole[149:].view(torch.int16))
```

Two bounds decide how far a window call may step back, and both are the caller's to keep:

- A draft can be dropped while the 64-token block that holds it is open. `gated_delta_product_window_limit(positions)` is the most tokens a window at each position may hold for every draft to stay droppable: `63 - positions % 64`, and 64 where the window's first token is a block's last. A window that holds more is served, but its drafts in front of the new block boundary can no longer be dropped.
- `conv_state` holds the inputs of the drafts: `[n_slots, 3 + num_spec_tokens, 704 H]` (`GdpBlockFused.conv_state_rows(num_spec_tokens)`, 0 to 20 drafts), read from the buffer on every call. A window call may start at most `num_spec_tokens` tokens behind the count the slot holds.

A window call that starts further back than either bound allows, one whose count does not lead from the slot's last call to its position, and a call without `num_accepted_tokens` behind tokens the slot holds are refused on the device like a position that does not match: NaN rows for that sequence, the slot refused until a call at position 0. A window call may hold any number of tokens (a prefill from the kept position is one), and a sequence it brings no token keeps its slot as it is, drafts included, when its position and count are ones the slot would accept (they are checked all the same; at position 0 the slot restarts). Calls with and without `num_accepted_tokens` mix on one slot; a three-row `conv_state` serves window calls that drop nothing.

A window call of at most 8 tokens per sequence on average (decided from the call's shape: its tokens against 8 times its sequences) steps its tokens one by one from the position it names, with the one-token step's arithmetic; the head of a sequence that steps back across a 64-row chunk of the block (behind tokens 21 or 42) first rebuilds its rows up to the position from the slot. The rule goes by the call's average, so a call that mixes one long prefill with many short windows steps the long one token by token: split such a call. A longer window call replays the open block from the state at its start, so its cost grows with the tokens the block holds. Both give the same bytes. A window call can be captured in a CUDA graph and replayed with other positions, counts and rows.

A draft does not change the bytes of the tokens in front of it, with one exception, in a window call that replays (more than 8 tokens per sequence on average): a non-finite value among a draft's k, v, beta or gate inputs makes the rows of the same call NaN whose three recurrence rows share a 64-row chunk with the draft's (the replay solves a chunk as a whole), the kept ones included. Nothing of it stays in the slot: the call that drops the draft returns the exact rows.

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

A call with `open_piece` is a span call: every sequence of the call is a run of a longer sequence's tokens that starts at token `positions[i]` of it, a multiple of 64, as one rank of a context-parallel run holds it. The carry is one row per sequence of the call in three caller-owned buffers, read at the span's start (not at position 0) and updated in place at its end: `state` (fp32 `[sequences, heads, 64, 128]`, the state at the span's last 64-token boundary), `conv_state` (`[sequences, 3, conv_channels]`, the last three input rows, the row of token `t` at index `t % 3`) and `open_piece` (fp32 `[sequences, heads, 256, 128]`, the open piece of a sequence past token 8192; see [Linear Attention](../LinearAttention.md), span calls). These are the bytes a slot's `state` row, `conv_state` row (three rows, a pool without draft rows) and the long region of a row of the `long_sequences` size hold after a prefill of the same tokens. Spans cut at multiples of 64 and run in order, each from the rows the span in front of it left, return the bytes of the stateless call over the whole sequences. A sequence's last span may end at any token.

```python
state = torch.zeros(1, heads, 64, 128, device="cuda")
conv_state = torch.zeros(1, 3, block.conv_channels, dtype=torch.bfloat16, device="cuda")
open_piece = torch.zeros(1, heads, 256, 128, device="cuda")
for start, end in ((0, 8192), (8192, 16384), (16384, tokens)):  # one rank after the other
    position = torch.tensor([start], dtype=torch.int64, device="cuda")
    cu = torch.tensor([0, end - start], dtype=torch.int32, device="cuda")
    out[start:end] = block(x[start:end], cu, conv_weight, A_log, dt_bias, norm_weight, state=state, conv_state=conv_state, positions=position, open_piece=open_piece)
```

Between ranks the three rows are what one rank sends to the next. A span call takes neither `open_chunk` nor `state_indices` nor `num_accepted_tokens` (a window call runs on slots; `TypeError`), takes `saved=` as the stateless call does (the record's rows are the stateless call's rows of the same tokens), and is forward only: an operand that requires grad is declined, and the backward of a context-parallel run is the caller's, per rank, from the saved rows and the handed state. It launches `pre` and `post` as a call on slots does, with the sequences of the call as the slots, and the op's span call between them. A position that is no multiple of 64, negative or past the token range gives that sequence NaN rows and leaves NaN in its `state` row and its `open_piece` row (its `conv_state` row is unspecified), so the span behind it returns NaN; a sequence without tokens keeps its three rows at a position a span may start at, position 0 included (the zero state a span at position 0 starts from is written only where the sequence has tokens; a call on slots zeroes the pool row of every sequence at position 0, as before), and gets the same NaN `state` and `open_piece` rows at a refused one; offsets that do not rise from 0 to the call's rows (read in 64 bits) give every row of `out` and every `state` and `open_piece` row of the call NaN. A call without any token is declined on the host as every call of the block is (`x` holds at least one token, `ValueError`), whatever its positions say: it runs nothing and the three rows keep their bytes.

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
| `conv_state` | `[n_slots, 3 + num_spec_tokens, 704 H]` | bf16 | The sequence's last convolution input rows, three and those of up to `num_spec_tokens` drafts (0 to 20, read from the buffer's shape): the row of token `t` of the sequence lies at index `t % rows`, and an index that holds no row of the last `rows` is unspecified and never read. Written. |
| `state_indices` | `[sequences]` | int32 or int64 | The slot of each sequence. |
| `positions` | `[sequences]` | int32 or int64 | The tokens each sequence has consumed before this call. |
| `out` | `[tokens, 64 H]` | bf16 | Written and returned. |
| `num_accepted_tokens` | `[sequences]` | int32 | Optional, a call on slots only: makes the call a window call. The tokens of each slot's last window call that are kept, its first included (1 behind any other call). Contiguous. |
| `saved` | a `GdpBlockSaved` | | Optional, a stateless call or a span call: caller-owned buffers the call writes its intermediate rows into (see above). |
| `open_piece` | `[sequences, heads, 256, 128]` | fp32 | Optional: makes the call a span call (see above); `state`, `conv_state` and `positions` then hold one row per sequence of the call. Updated in place. |

`state`, `open_chunk`, `conv_state`, `state_indices`, `positions`, `out`, `num_accepted_tokens`, `saved` and `open_piece` are keyword arguments; a call passes all five slot operands, none of them (the stateless call), or `state`, `conv_state` and `positions` with `open_piece` (a span call). Every operand is a tensor on the entry's device, and `cu_seqlens`, `state_indices`, `positions` and `num_accepted_tokens` are read on the device: no forward reads a device value on the host.

## Slots

A slot is one row of the three caller-owned buffers `state`, `open_chunk` and `conv_state`. The first two are the slot buffers of `gated_delta_product(..., call_invariant=True, state_indices=..., open_chunk=..., positions=...)`, with that op's layout. A sequence should stay with one of the two: the op does not maintain `conv_state`, so a sequence advanced through the op alone leaves the block's convolution rows behind.

`positions[i]` is the number of tokens sequence `i` has consumed. At position 0 the sequence starts from a zero state and whatever its slot held is ignored. This differs from the op in one point: the block zeroes the slot's `state` row at position 0, where the op takes that row as the caller's initial state.

The recurrence's guards apply to the block's output. A position that does not match the one the slot holds (for a window call: one its count does not lead to, or one out of its reach), a slot outside the pool, and a slot that two sequences of one call name give NaN rows of `out` for that sequence and leave the slot refused until a call at position 0. The other sequences of the call are not affected.

`cu_seqlens` is read on the device, so the host does not check it. The block's first kernel does: when the offsets do not partition the call's rows (they must start at 0, be sorted and end at the row count), the call is refused on the device. Every row of `out` is NaN, no sequence consumes a row and nothing is read or written outside the operands. A slot named at its own position keeps every byte, so its sequence can go on with a later call. The positions of the call are still applied as for a call of empty sequences: a sequence at position 0 restarts its slot, and a wrong position or a slot named twice leaves that slot refused until a call at position 0.

A call bumps the autograd version of `out`, `state`, `open_chunk` and `conv_state` (inference tensors have none), also when the C++ launcher replays the call, so the backward of a graph that saved one of them before the call raises instead of reading the new bytes. A call declined in front of its first launch writes nothing and bumps nothing. The replay of a captured CUDA graph runs no Python and bumps nothing.

No slot is written before the host checks of the block and of the recurrence's slot operands pass, so a call that one of these checks refuses leaves `state`, `open_chunk` and `conv_state` as they were.

## How a call runs

A call on slots launches three stages on torch's current stream of the entry's device:

1. `pre` (`python/cudnn/linear_attention/frost/kernel/gdp_block_f16.py`), one launch of two kinds of thread blocks: the prep blocks (convolution, SiLU, the L2 norm of q and k, gate and beta, written as the recurrence's operands) and the restart blocks, which zero the `state` row of every sequence at position 0 and check the offsets;
2. the recurrence, the slot forward of `gated_delta_product` served by `gdp_step_frost`;
3. `post`, again one launch of two kinds of thread blocks: the norm blocks, which write `out`, and the state blocks, which store each sequence's last convolution input rows in its slot, as many as the slot holds (a one-token call writes one row and moves none).

In a window call `pre` also passes each sequence's count on to the recurrence, as 0 (which the recurrence refuses) where the call starts further behind the slot's count than `conv_state` holds inputs for, and the recurrence runs either its token loop (a verdict launch and the step kernel over each sequence's window: four launches in all) or its replay of the open block followed by the fill of the one-token step's rows.

The six operand tensors between the stages (seven in a window call, with the counts `pre` passes on) and the recurrence's own output and workspace are allocated per call through torch.

On a long call a prep thread walks a run of up to eight consecutive rows and keeps the three rows in front in registers. The run length is a function of the call's token count alone, and the output bytes are the same for every run length.

The whole call is one function of the [C++ launcher](../../utilities/cpp_launcher.md). Once a signature (every operand's dtype, shape, strides and device, and the head count) has been called a few times, its later calls allocate and launch from C++ and skip the entry's Python, the checks included. A call whose operands are less aligned or overlap differently than the recorded one runs the Python again. A decode call can be captured in a CUDA graph and replayed at later positions.

`GdpBlockFused.compile(...)` takes the operands of a call (a stateless call, a call on slots, a window call with `num_accepted_tokens`, a span call with `open_piece`), raises the typed declines that call raises on the host, and builds what that call builds: the block's two launches, the recurrence's plan for the call's shape and the launches that plan runs. It launches nothing and writes no operand; no value of an operand is read (only its metadata and address), and the scratch rows of a call of that size are allocated and dropped. The same call behind it compiles nothing, so a server that calls `compile()` at start-up for each kind and size class of call it makes keeps the kernel builds out of its first requests: a stateless call, a prefill on slots, a one-token decode step, a window call and a span call each have launches of their own, and so do slot rows of the long size, a stateless call past 8192 rows, a window call of many tokens and, at few heads, another sequence count. On the parts measured, the builds left to the first call took seconds per kind with an empty kernel cache (1 to 3 s for a one-token decode step, 3 to 23 s for the others) and up to 190 ms with a filled one; behind `compile()` the first call took 1 to 7 ms (24 ms in one sample). A later call of another shape builds its plan (1 to 3 ms). Not covered by `compile()`: the two refusals torch raises while a stateless call records its graph (an `out` view or an inference operand that autograd cannot take), the backward of such a call (torch's), the index table the first span call makes, and the cuDNN handle of another thread. `compile()` cannot run inside a C++ launcher recording or inside a caller's own `cpp_launcher.building()` block (`RuntimeError`).

## Limits and declines

Every decline is typed and names the operand.

- `NotImplementedError`: a head count that is odd or outside 2 to 80; a part outside compute capability 10.x; operands off a CUDA device; a CuTe DSL older than 4.8.0 or missing; an operand of a call on slots or of a span call that requires grad outside `torch.no_grad()` (also on a call replayed from C++); an operand with torch's lazy negative bit (`Tensor.is_neg()`, also on a replayed call: the kernels read the stored bytes); a CuTe DSL whose compiler cannot target the part; `batch_invariant` or `call_invariant` other than `True`; a `conv_state` of more than 23 rows per slot.
- `TypeError`: an operand that is not a tensor, one of another dtype than the table's, a call with some of the five slot operands and not the others, or a stateless call or a span call with `num_accepted_tokens`.
- `ValueError`: a shape, stride, alignment or device other than the table's, a slot pool without a slot, a written buffer (`out`, `conv_state`, `state`, `open_chunk`, `open_piece`, the rows of `saved`) that shares bytes with another operand, and the backward of a stateless call whose offsets did not partition its rows.

A call holds at most `(2^31 - 1) // (384 H)` tokens (233016 at 24 heads): the block addresses its k rows by element in 31 bits, and a larger call raises `ValueError`. The recurrence's limits hold: a call holds 1 to 4096 sequences, and a sequence over a slot holds at most 8192 tokens in `open_chunk` rows of the default size. With rows of `gated_delta_product_open_chunk_size(H, long_sequences=True)` (131072 bytes per head larger) a sequence may pass 8192 tokens, as it may in the stateless call: the recurrence then cuts it by the fixed schedule of `call_invariant` (a boundary at token 8192, then every 2048 tokens up to 32768, then every 8192), and prefill, chunked prefill and decode across those boundaries still return the same bytes. A window call (`num_accepted_tokens`) runs inside a sequence's first 8192 tokens, on rows of the default size: rows of the long size raise `ValueError`, and a window that would pass token 8192 is refused like a position that does not match.

Not served: the backward of a call on slots, an output mask, a quantized output, and a draft that crosses a 64-token block boundary and is dropped afterwards.

## Determinism

See the [determinism status page](../determinism.md) for the status row and the [qualification record](../../../test/python/determinism_goldens/README.md#fused-gdp-block-2026-12-14) for the tests and the devices they ran on. SM100, SM103 and SM107 are verified on compute capability 10.0, 10.3 and 10.7.
