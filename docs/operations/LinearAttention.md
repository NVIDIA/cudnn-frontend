# Linear Attention

Chunked prefill and backward linear attention kernels for Mamba-2, GDN, GDP, KDA, and GDN-2 served by the open-source FROST kernels through the Python frontend. Every variant has a forward, a full backward, and a pair of summary operations for context parallelism.

| Variant | Recurrence (per token `t`) | PyTorch op | Graph nodes |
|---|---|---|---|
| GDN (Gated DeltaNet) | `S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T`, scalar `alpha_t`, scalar `beta_t` | `gated_delta_net` | `GDN`, `GDN_BWD`, `GDN_SUMMARY`, `GDN_SUMMARY_BWD` |
| KDA (Kimi Delta Attention) | GDN with a per-key-channel decay `alpha_t in (0, 1]^K` | `kimi_delta_attention` | `KDA`, `KDA_BWD`, `KDA_SUMMARY`, `KDA_SUMMARY_BWD` |
| GDN-2 | KDA with a per-key erase gate `beta_t in R^K` and a per-value write gate `w_t in R^V` | `gated_delta_net_v2` | `GDN2`, `GDN2_BWD`, `GDN2_SUMMARY`, `GDN2_SUMMARY_BWD` |
| GDP (Gated DeltaProduct) | GDN with `n = num_householder` beta-gated Householder updates per token, one scalar decay per token | `gated_delta_product` | `GDP`, `GDP_BWD`, `GDP_SUMMARY`, `GDP_SUMMARY_BWD` |
| Mamba-2 (SSD) | `S_t = exp(A dt_t) S_{t-1} + dt_t B_t x_t^T`, `dt_t = clamp(softplus(dt_t + dt_bias), dt_min, dt_max)`, no erase term | `mamba2` | `MAMBA2`, `MAMBA2_BWD`, `MAMBA2_SUMMARY`, `MAMBA2_SUMMARY_BWD` |

The ops live in `cudnn.linear_attention.ops` and are PyTorch custom operators with autograd formulas; the summary ops are `<op>_summary` and `<op>_summary_bwd`. The same graph nodes are available on the Python graph API.

## Support Matrix

Requires an SM100 / SM103 / SM107 GPU (Blackwell data center) and the CuTe DSL runtime the package depends on (`nvidia-cutlass-dsl`, a required dependency except on Windows ARM64; these kernels need 4.8.0 or newer and the engines decline with an error that names the installed version otherwise). On Windows ARM64, the CuTe DSL and TVM-FFI runtime dependencies are excluded from the base installation, so the base install does not enable these kernels there. One linear-attention node per graph.

| | GDN | KDA | GDN-2 | GDP | Mamba-2 |
|---|---|---|---|---|---|
| `q`/`k` head dim `K` | 64, 128 | 64, 128 | 64, 128 | 64, 128 | 128 (`N`, the state dim of `B` / `C`) |
| `v` head dim `V` | 64, 128 | 64, 128 | 64, 128 | 64, 128 | 64 (`P`, the head dim of `x`) |
| gate `g` | `[T, HO]` scalar | `[T, HO, K]` per channel | `[T, HO, K]` per channel | `[T, HO]` scalar, on real tokens | `dt [T, H]` raw step logits |
| write / erase gates | `beta [T, HO]` | `beta [T, HO]` | `beta [T, HO, K]`, `w [T, HO, V]` | `beta [T * n, HO]` | none (`dt` is both the decay exponent and the write strength) |
| gate forms | `gate_domain` log or linear, `safe_gate` (`-exp(a_log) softplus(g + dt_bias)`), `use_beta_sigmoid_in_kernel`, `allow_neg_eigval` | same plus `gate_lower_bound` | same plus `beta_guard` (needs `use_qk_l2norm_in_kernel`) | same as GDN | `dt_softplus`, `dt_bias`, `dt_min`, `dt_max`, `A [H]`, skip `D [H]` or `[H, P]`, output gate `z` |
| `use_qk_l2norm_in_kernel` | ✅ | ✅ | ✅ | ✅ | n/a |
| `qk_l2norm_eps` (additive epsilon of the q/k normalization) | fixed `1e-6` | fixed `1e-6` | fixed `1e-6` | ✅ any normal fp32 value, default `1e-6` | n/a |
| `output_context` (forward intermediates kept for the backward) | ✅ | ✅ | ✅ | ✅ | ✅ |
| recurrent state | `initial_state` / `final_state`, `[N, HO, V, K]` | same | same | same | `[N, H, P, N]` |
| `state_checkpoints` (`checkpoint_every_n_tokens`) | multiple of 16 | multiple of 16 | multiple of 16 | multiple of 64 expanded sub-tokens | multiple of 128 |
| `checkpoint_after_block` (rows hold the state after each block) | ✅ | ✅ | ✅ | ✅ | ✅ |
| `state_indices` (paged state pool, forward only) | ✅ | ✅ | ✅ | ✅ | ✅ |
| `overwrite_initial_state` (in place, inference) | ✅ | ✅ | ✅ | ✅ | ✅ |
| `batch_invariant` | ✅ | ✅ | ✅ | ✅ | ✅ |

`T` is the total token count of the packed batch, `N` the number of sequences.

### GDN on Hopper (SM90)

On SM90, `GDN` and `GDN_BWD` run on `gdn_hopper_cuda`, a CUDA engine compiled with NVRTC from the SM90 KDA kernels in their scalar-gate build. It is the default there; `plan_name="gdn_hopper_cuda"` pins it.

- It serves packed THD BF16 `q` / `k` / `v` with equal head counts and `K` = `V` = 128, a log-space FP32 gate, a post-sigmoid FP32 `beta`, and an optional FP32 or BF16 state.
- The forward runs one chain per (sequence, head), so `batch_invariant` is served with the same kernels.
- It declines `use_qk_l2norm_in_kernel`, `safe_gate`, `use_beta_sigmoid_in_kernel`, the linear gate domain, `allow_neg_eigval`, `state_checkpoints`, `state_indices`, `overwrite_initial_state`, `output_context` and the summary / context-parallel ports.
- Of those, `use_qk_l2norm_in_kernel` and a forward `safe_gate` run on the cuTile engine `gdn_cutile`, which needs the `cuda.tile` runtime, CUDA 13.3 or newer and an FP32 state. It also serves FP16 `q` / `k` / `v` and head dims other than 128 (up to 256). The rest have no SM90 engine, and those graphs raise `cudnnGraphNotSupportedError` on SM90.
- KDA has its own SM90 engines (`kda_hopper_cuda`, then `kda_hopper`, forward only), not described here. GDN-2, GDP and Mamba-2 have no SM90 engine.

## Layout

All operands use the packed THD layout, where the tokens of every sequence are concatenated with `cu_seqlens` (`[N + 1]`) giving the sequence boundaries. For example, a dense batch of `N` equal-length sequences is `cu_seqlens = [0, T, 2T, ...]`.

Operands may be strided views, as the engines build their TMA descriptors from the buffer strides. The innermost (head-dim) axis must be contiguous, and a `[T, heads, dim]` tensor, which the kernels move through TMA, needs a 16-byte aligned base and outer strides; the engine raises a `ValueError` otherwise. A column slice of a wider per-token buffer (for example the `q`, `k`, `v` pieces of one fused projection) whose token pitch and column offset are multiples of 16 bytes is accepted directly, forward and backward, without `.contiguous()`. Tensors are rank 3 (`[T, heads, dim]`).

## Additional Semantics

- **States and checkpoints.** `output_final_state=True` returns the per-sequence state after the last token. `checkpoint_every_n_tokens > 0` also returns the state series, one entry every `n` tokens strictly before each sequence end, as a non-differentiable checkpoint that the backward can reuse instead of recomputing. `state_indices` turns `initial_state` into a pool `[N_pool, ...]` addressed per sequence, written back in place. The rows are io dtype by default and fp32 with `checkpoint_dtype=torch.float32`; in the forward the states and the rows may also be fp8 (e4m3fn, e5m2). `state_indices` takes int32 or int64 indices and composes with checkpoints; the pool may be a strided view with a unit-stride innermost axis and 16-byte aligned, non-overlapping outer strides.
- **Q/K normalization epsilon.** `use_qk_l2norm_in_kernel` normalizes every `K`-wide head row as `x / sqrt(sum(x**2) + eps)` in fp32 and rounds it to the io dtype. `eps` is `1e-6`; GDP takes another value as `qk_l2norm_eps` (the `qk_l2norm_eps` attribute of the four GDP graph nodes), on `gated_delta_product`, `gated_delta_product_summary`, `gated_delta_product_summary_bwd` and the raw `torch.ops.cudnn.gated_delta_product_bwd`. It must be a finite, positive, normal float32 value, and a value other than the default requires `use_qk_l2norm_in_kernel`; anything else raises instead of being ignored. The backward projects `dQ` / `dK` through the normalization from the stored fp32 inverse norms and normalized rows, so autograd runs it at the forward's epsilon. A row's gradient scales with its inverse norm, at most `1 / sqrt(eps)`: with a small epsilon the gradients of near-zero rows grow accordingly and can leave the fp16 range (bf16 keeps the fp32 exponent range). The epsilon is a launch argument of the normalize kernel, not a compile key: each distinct value builds its own plan, and no kernel is compiled for it, so a schedule that changes it between steps pays no JIT. Under context parallelism give every op of a rank the same value: a summary's context holds the rows that summary normalized, and the op that reads it normalizes only what the context does not hold.
- **Forward context.** `output_context=True` (GDN, KDA, GDN-2, GDP, Mamba-2) also returns the uint8 context the forward leaves for the backward of the same tokens: the piece transitions of a chained forward, the states its pieces start from (without `checkpoint_every_n_tokens`) and, for GDN and GDP, its chunk factors and the normalized `q` / `k` rows under `use_qk_l2norm_in_kernel` (GDP at `V = 64`); for Mamba-2 the transitions are its pieces' log2 decay products. Autograd hands it to the backward, which reads them instead of recomputing; the gradients are bitwise the same with and without it.
- **Checkpoint conventions.** By default row `j` of a sequence of `L` tokens is the state before block `j` (after `j * n` tokens): row 0 is the incoming state, the sequence end is excluded, `ceil(L / n)` rows per sequence and `T // n + N` rows of capacity. With `checkpoint_after_block=True` row `j` is the state after block `j` (after `(j + 1) * n` tokens): the incoming state is never stored, an aligned sequence end is stored and equals `final_state`, `floor(L / n)` rows per sequence (none for a sequence shorter than `n`) and `T // n` rows of capacity. A backward node given after-block rows does not seed from them; it recomputes the series as it does without checkpoints.
- **batch_invariant.** Each sequence's results are bitwise independent of the batch composition (whole-sequence scheduling; split-K load balancing is disabled).
- **Clamps and guards.** Mamba-2's `dt` clamp zeroes the gate gradient where active. GDN-2's `beta_guard` is recomputed, not differentiated, in the backward.
- **Engines.** On SM100 / SM103 / SM107 the FROST engines serve these nodes and are pure pass-through: `check_support` verifies the kernel-native dtypes and head dims listed above and declines everything else. A plan can be pinned by name through `plan_name` (for example `gdn_frost`, `mamba2_frost`, `mamba2_summary_frost`). On SM90, GDN runs on `gdn_hopper_cuda`, with `gdn_cutile` taking the declined graphs it serves (GDN on Hopper, above), and KDA on `kda_hopper_cuda` / `kda_hopper`.
- **call_invariant (GDP).** `gated_delta_product(..., call_invariant=True)` (the `call_invariant` attribute of the `GDP` node) computes a token's output and the state behind it by one rule whatever the call around the token is, so a prefix of a sequence returns the bytes the whole sequence returns for those tokens. The chunk factor `T^-1` is built by forward substitution in row order, three rows (one token) at a time (`python/cudnn/linear_attention/frost/common/rowwise_inverse.py`), instead of the blocked 8, 16, 32, 64 inverse, so a row depends only on the rows in front of it; the chunk-factor pass (`python/cudnn/linear_attention/frost/kernel/gdn_tinv_f16.py`) builds it for all chunks in front of the prefill, which loads it. The state-times-query product, its rescale by the gate prefix and the output readout run once per 64-row chunk instead of once per three-chunk block, each chunk writing the tokens whose last row it holds. The bytes differ from the default's, and both forms can be used in one process. The `gdp_step_frost` engine serves it and `gdp_frost` declines it: forward only (the backward of such a forward is declined, there is no backward kernel that mirrors it), with `batch_invariant=True`, `num_householder = 3`, `K = 128`, `V = 64`, no checkpoint rows, no context-parallel summaries and no context. A call takes any number of tokens; every sequence runs as one work item per head, so a sequence longer than 8192 tokens is not cut into parallel pieces. Anything else is declined by name instead of running the default arithmetic.
- **open_chunk (GDP slots).** `call_invariant` makes a token's bytes independent of the call only when the call starts at a 64-token block boundary of the sequence: a resume from the state inside a block rounds differently. `gated_delta_product(..., call_invariant=True, state_indices=..., open_chunk=..., positions=...)` makes a sequence resumable at any token. A slot is one row of two caller-owned buffers addressed by `state_indices`: the fp32 `initial_state` pool row, which holds the state at the sequence's last 64-token boundary, and a row of `open_chunk`, a uint8 `[N_pool, gated_delta_product_open_chunk_size(H, HV, HK)]` buffer that holds the inputs of the tokens behind that boundary (at most 63) and, per head, the open 64-row chunk of the one-token step. `positions` gives the tokens each sequence has consumed (`[N]` integers; position 0 starts a sequence from the pool row as its initial state and ignores what the buffer row holds). A CUDA int32 or int64 tensor is used as it is; a CPU tensor or a sequence is checked on the host against `cu_seqlens`, which is read back (one synchronization), and copied. A call of several tokens replays the open tokens with its own from the boundary state; a call of one token per sequence (decode) continues the open chunk from the slot instead of replaying it. Either returns `O` for its own tokens only and leaves the slot at the new position. Outputs, the pool row and the slot's live bytes are those of one call over the whole sequence however the sequence is cut into calls, and whatever else the batch holds.
  - Row layout, 16 + 149520 bytes per head at `H = HV = HK` (3.59 MB at 24 heads; `python/cudnn/linear_attention/frost/common/gdp_slot.py`): an int64 position and an int64 format word (layout version, head counts and dtypes), then for the 64 tokens of a block the k rows `[64, 3, HK, 128]` and v rows `[64, 3, HV, 64]` in the io dtype, beta `[64, 3, HO]` and g `[64, HO]` in the call's dtypes (4 bytes reserved per value), then per head 74768 bytes of the one-token step: the head's own position, the number of the sequence that last took the head in a one-token call (a second sequence of a call on the slot finds it), the open tokens' log2 gates and betas as fp32, the state at the start of the open 64-row chunk (rounded to the io dtype, and in fp32 behind the block's first chunk, whose start is the pool row), and the open chunk's rows of the chunk factor, of Y and of the rounded U. Live are the rows of the open tokens and of the open chunk; what lies behind them is not specified and never read (`gdp_slot.live_bytes`). The head counts are the call's, so one process serves several of them, each with its own buffer.
  - Guard: at a position other than 0 the call compares it with the position the slot holds, and the format word with the call's. On a mismatch (another sequence's slot, a skipped or repeated call, other head counts or dtypes, a buffer of another layout version) that sequence's rows of `O` are NaN and the slot is marked invalid, so every later call on it returns NaN until a call at position 0 restarts it; the other sequences of the call are not affected. The comparison runs on the device and costs no host read. `cu_seqlens` is not part of it: as for every op of the family it must partition the call's tokens, which host positions check and device positions do not (a sequence whose range leaves the call is refused, and rows that no sequence covers are not written). A position passed on the device that is negative or would take the sequence past 8192 tokens, and a `state_indices` entry outside the pool, are refused the same way (host positions of that kind raise). Two sequences of one call that name one slot are both refused the same way (NaN rows for both, the slot left invalid), in a call of one token per sequence and in any other. The state row of an invalid slot is unspecified. The kernels write `open_chunk` and the pool while they read the call's operands: a call in which either buffer shares bytes with q, k, v, g, beta, `cu_seqlens`, `state_indices`, `positions` or the other buffer raises `ValueError` before anything runs. The guard covers the slots, not the values: a NaN or an infinity in a sequence's rows stays in that sequence and its slot (the other sequences, slots and pool rows of the call are not touched), but its rows are then not the bytes of another cut, and one call can return NaN for the earlier tokens of the 64-row chunk that holds it where a call that ended before it returned numbers.
  - Limits: `gdp_step_frost` serves it under the `call_invariant` conditions with an fp32 pool; `gdp_frost` and a pool of another dtype are declined by name. The state output of a slot call is the pool: a `GDP` node with `open_chunk` and without `overwrite_initial_state` is declined by name, and a `final_state` bound to another buffer than `initial_state` raises `ValueError` before a kernel runs (the op binds the pool). A sequence over a slot holds at most 8192 tokens (a longer one runs a chain of pieces, which this form does not have); a batch may hold more. A call holds 1 to 4096 sequences. q and k are normalized by the caller: the slot keeps the k rows as given, so `use_qk_l2norm_in_kernel` is declined.
  - How a call runs: `open_chunk` and `positions` are operands of the `GDP` node, and the engine reads and writes the slots on the device (`python/cudnn/linear_attention/frost/kernel/gdp_open_chunk_f16.py`). A first kernel checks the positions, appends the call's rows that the open block takes to the slot, and writes on the device where each sequence's rows lie: a sequence plan (`python/cudnn/linear_attention/frost/common/thd.py`) that the forward's prologue turns into per-sequence descriptors, so the forward reads a sequence's k and v rows from its slot or from the call, and its q and `O` rows from the call's tokens alone. One `call_invariant` forward follows, from the pool: each sequence runs as one sequence of it, its open block from the slot's rows (when the sequence has open tokens, or brings less than a block) and every later token from the call's rows, and the forward stores the state at the sequence's last 64-token boundary on the way. That holds where the call's k and v rows lie back to back, as the slot's do; with k or v given as a view whose rows are spaced apart, the open blocks and the tokens behind them run as two forwards (the second for a call of 2 tokens or more), and a forward none of whose sequences has tokens launches without work. Both return the same bytes. A last kernel stores the tokens behind the new boundary in the slot and writes the header, and a fill kernel brings each head's step region to the new position from the stored rows, one 64-row chunk of the open block per pass (the chunk's `Y`, its factor by the same row-order substitution, and either the chunk's close or its rows of the factor, `Y` and `U`), with the bytes the step leaves. A call of N tokens over N sequences is one launch of the step (`python/cudnn/linear_attention/frost/kernel/gdp_step_f16.py`), one thread block per sequence and head: it checks the head's position, records the token's rows, and continues the open chunk from the slot (gate sums, Y, the factor's three rows by the same row-order substitution, U, the output; at a chunk's last row the state of the next chunk, at a block's last token the pool row). The step is chosen by the call's shape alone and runs each sequence's tokens in order, so a call of that shape whose `cu_seqlens` is not one token each returns the same bytes. Plans the step does not serve (FP16 rows, `safe_gate`, `use_beta_sigmoid_in_kernel`, k or v head counts other than the q heads) run every call by replay and leave the step regions unwritten. The launches and their shapes follow from the operand shapes, never from a position: the call allocates what a call without slots allocates (`O` and the workspace), reads nothing back, runs under CUDA-graph capture and replays at other positions, and is taken over by the C++ launcher like any other call.
- **train_states (GDP stateless training forward).** A `call_invariant` call without `initial_state` and without slots runs whole sequences from the zero state. Pass `train_states`, a caller-owned fp32 buffer `[slots, HO, 64, 128]`, and the same launch also stores the state each 64-token block of each sequence starts from: per sequence in call order, the zero state, then the state after each 64 tokens short of its end, the sequences' rows back to back. `O` and `final_state` keep the bytes of the call without the buffer, a sequence's rows do not depend on the other sequences of the call, and row `j` is bitwise the state-pool row an `open_chunk` slot holds once the sequence has consumed `64 * j` tokens. Nothing is copied: the kernel's state warps write each row from the fp32 state they hold when a block starts (`python/cudnn/linear_attention/frost/kernel/gdn_prefill_f16.py`), and the row a sequence starts at is counted on the device from `cu_seqlens`, once per call, by the forward's prologue.
  - Sizing: `gated_delta_product_train_state_slots(total_tokens, num_sequences)` rows are enough for any split of the tokens (a sequence of `L` tokens stores `ceil(L / 64)` rows; the bound is `min(T, (T + 63 * N) // 64)`, at least 1), and a buffer with fewer rows is refused from the call's shapes, with no read of `cu_seqlens`. `gated_delta_product_train_state_rows(seq_lens)` names each sequence's rows. Rows behind the last sequence's are not written.
  - Use: the layout is the one the default backward takes as `state_checkpoints`, so `torch.ops.cudnn.gated_delta_product_bwd(dO, q, k, v, g, beta, cu_seqlens, 3, scale, state_checkpoints=train_states, checkpoint_every_n_tokens=192, batch_invariant=True)` (with `call_invariant` left off: no engine serves a backward graph that carries it) starts every block from the forward's own state. fp32 rows at a cadence above one 64-row chunk are seeds: the backward regenerates the states inside a block with the default arithmetic, so its gradients agree with an fp32 model of the recurrence within the backward's tolerance, not bitwise. A seeded backward reads a sequence's start from its row 0 and never from `initial_state`; rows that are not the forward's give a wrong gradient without an error.
  - Limits: the buffer is contiguous, 16-byte aligned, on the operands' device, and shares no bytes with another operand (`ValueError`; another dtype is a `TypeError`). `initial_state`, `state_indices`, `open_chunk`, `positions`, `overwrite_initial_state`, `checkpoint_every_n_tokens`, `checkpoint_dtype`, `checkpoint_after_block`, a context and context-parallel summaries cannot combine with it, and it needs `call_invariant=True` (`ValueError`; `gdp_frost` declines a `GDP` node with the operand by name). The call is forward only: an operand that requires grad while grad is enabled is refused (`NotImplementedError`), so run it under `torch.no_grad()` or inside an `autograd.Function`. The written buffer's version counter moves (an inference tensor has none); a call the checks decline in front of the launch wrote nothing and moves no version, so a graph that saved the buffer's rows stays valid. Where the call runs through its custom op, torch moves the version of a mutated argument in front of the op's body. With plain tensors under a dispatch or function mode, a trace or the profiler, the buffer's own checks run in front of the op and their declines move nothing, while a decline for another operand's sake moves the buffer's version; tensor subclasses reach the op directly, so every decline of the op's body moves it there. A `torch.compile`d call with the buffer was not run. Offsets that do not partition the call's tokens store nothing outside the buffer.
- **Fused block (GDP).** `cudnn.GdpBlockFused` runs the block around this recurrence as one direct-call entry on the same slots: the causal convolution and SiLU of the q, k and v rows, the L2 norm of q and k, the gate and beta activations, the `open_chunk` slot forward above and the gated RMS norm of the output, with a third slot buffer for the convolution's last three input rows. A prefill, a chunked prefill and one-token decode calls of a sequence return the same bytes. See [Fused GDP Block](linear_attention/gdp_block_fused.md).
- **Custom-op dispatch.** In eager mode every op here skips the `torch.library` custom-op dispatch, which costs more host time than the op's own Python. `kimi_delta_attention`, `gated_delta_net`, `gated_delta_net_v2`, `gated_delta_product` and `mamba2` apply the same forward and autograd formula through a plain `torch.autograd.Function` (the output's `grad_fn` is `EagerKdaBackward`, `EagerGdnBackward`, `EagerGdn2Backward`, `EagerGdpBackward` or `EagerMamba2Backward`); the summary and summary-backward ops, whose outputs are non-differentiable, call their body directly. Under `torch.compile`, `torch.jit.trace`, the autograd profiler (so traces show `cudnn::<op>_fwd` / `_bwd`), a torch function or dispatch mode, a functorch transform, or tensor subclasses they call the custom op, and a `create_graph=True` backward runs the custom backward op, so differentiating it again raises as before. The backward of an eager forward checks the same conditions again when it runs, so a trace, mode or transform started after the forward still sees the backward op. The state-overwriting forwards (`overwrite_initial_state=True`) always call the custom op.
- **C++ launcher.** On the FROST engines the forward and backward of KDA, GDN, GDN-2, GDP and Mamba-2, and every family's summary and summary backward, run through the [C++ launcher](../utilities/cpp_launcher.md): once a call with the same tensor shapes, strides, dtypes and options has run 16 times, the kernels launch from C++ and the op's Python (checks, graph and engine dispatch, workspace carving) is skipped. A recording is looked up by the call's signature (every argument's type, the tensors' shapes, strides, dtypes and device, the values of the other arguments, and the current CUDA device), never by tensor values: a call that differs only in tensor values, new `cu_seqlens` values with the same `N` included, finds the same recording. A call the launcher cannot record, or whose tensors a recording cannot take (a less aligned address, for one), keeps running the op's Python; so does a backward whose incoming gradient is a broadcast view (`out.sum().backward()`), which the op's Python materializes. The [launcher's guide](../utilities/cpp_launcher.md) lists the conditions. `CUDNN_FRONTEND_CPP_LAUNCHER=0` turns the launcher off; `=verify` checks every call against its recording.

## Example

```python
import torch
from cudnn.linear_attention.ops import gated_delta_net, gated_delta_net_summary, gated_delta_net_summary_bwd, mamba2

T, H, K, V = 4096, 16, 128, 128
cu_seqlens = torch.tensor([0, 1000, 2500, T], dtype=torch.int32, device="cuda")
q = torch.randn(T, H, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
k = torch.randn(T, H, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
v = torch.randn(T, H, V, dtype=torch.bfloat16, device="cuda", requires_grad=True)
g = -torch.nn.functional.softplus(torch.randn(T, H, device="cuda"))
beta = torch.sigmoid(torch.randn(T, H, device="cuda"))

o, final_state = gated_delta_net(q, k, v, g, beta, cu_seqlens, output_final_state=True, use_qk_l2norm_in_kernel=True)
o.sum().backward()

P, N, G = 64, 128, 2
x = torch.randn(T, H, P, dtype=torch.bfloat16, device="cuda")
dt = torch.randn(T, H, device="cuda")
A = -torch.exp(torch.randn(H, device="cuda"))
B = torch.randn(T, G, N, dtype=torch.bfloat16, device="cuda")
C = torch.randn(T, G, N, dtype=torch.bfloat16, device="cuda")
y, final_state = mamba2(x, dt, A, B, C, cu_seqlens, D=torch.ones(H, device="cuda"), output_final_state=True)
```

GDP with a custom normalization epsilon; the autograd backward uses the same value:

```python
from cudnn.linear_attention.ops import gated_delta_product

n = 3  # Householder updates per token: k, v and beta carry T * n rows
k3 = torch.randn(T * n, H, K, dtype=torch.bfloat16, device="cuda", requires_grad=True)
v3 = torch.randn(T * n, H, V, dtype=torch.bfloat16, device="cuda", requires_grad=True)
beta3 = torch.sigmoid(torch.randn(T * n, H, device="cuda"))
o, _ = gated_delta_product(q, k3, v3, g, beta3, cu_seqlens, n, use_qk_l2norm_in_kernel=True, qk_l2norm_eps=1e-10)
o.sum().backward()
```

Benchmarks against the reference implementations are in `benchmark/linear_attention/`.

## Context Parallelism

The five families support chunkwise context parallelism. We leave the all-gather of the summary to the framework-level, but we compute the summaries and combine them.

Each rank summarizes one boundary sequence. `<op>_summary` for the last local sequence from a zero state for the forward, and `<op>_summary_bwd` on the first local sequence from a zero outgoing-state gradient for the backward. Each returns a state row and the span's transition operator. After the all-gather, the forward on rank `rank` takes `gathered[preceding_rank_start:rank]` and the backward `gathered[rank + 1:following_rank_stop]`, in ascending rank order. The fold is inside the ops. The forward takes the preceding ranks' slices as `preceding_state_update` and `preceding_transition`. The raw backward op `torch.ops.cudnn.<op>_bwd` takes the following ranks' slices as `following_state_grad` and `following_transition` and folds them into the gradient state the last local sequence starts from.

When a KDA caller already retains the packed-forward transition, it can request
the reverse G term alone with `output_transition=False`. On SM90, a supported
BF16 packed K=V=128 graph with equal head counts, int32 offsets,
`batch_invariant=True`, and no final-state gradient automatically prefers a
state-only plan. The plan specializes the ordinary Hopper backward's
preparation and reverse scan, omitting the `v`/forward operand work, forward
scan CTAs, chunk-state materialization, and token-gradient intermediates. The
returned FP32 state remains byte-for-byte equal to the ordinary reverse scan.
Unsupported shapes fall through to another G-only summary provider; callers do
not select a Hopper plan. The selected plan uses caller-owned workspace, so
query `graph.get_workspace_size()` rather than hard-coding its size.

## Context Parallelism Example

Below, we show an example of using context parallelism in practice.

```python
# forward prepare: the LAST local sequence from a zero state
h, m = gated_delta_net_summary(k, v, g, beta, cu[-2:])  # fp32 [1, HO, V, K] and [1, HO, K, K]
# all-gather h[0] / m[0] into h_all / m_all
o, _, checkpoints, composed = gated_delta_net(
    q, k, v, g, beta, cu, scale=scale,
    preceding_state_update=h_all[pre_start:rank], preceding_transition=m_all[pre_start:rank]
)
# backward prepare: the FIRST local sequence from a zero outgoing-state gradient
g_, t = gated_delta_net_summary_bwd(q, k, g, beta, dO, cu[:2], scale=scale, output_transition=True)
# all-gather g_[0] / t[0] into g_all / t_all
dq, dk, dv, dg, dbeta, _, d_a_log, d_dt_bias = torch.ops.cudnn.gated_delta_net_bwd(
    dO, q, k, v, g, beta, cu, scale,
    composed_initial_state=composed if composed.numel() else None,
    state_checkpoints=checkpoints if checkpoints.numel() else None,
    following_state_grad=g_all[rank + 1 : fol_stop], following_transition=t_all[rank + 1 : fol_stop],
)
```
