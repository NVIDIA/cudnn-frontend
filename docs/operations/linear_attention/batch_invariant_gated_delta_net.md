# Batch-invariant Gated Delta Net forward

**Experimental.** `cudnn.ops.gated_delta_net_forward(..., batch_invariant=True)` runs the batch-invariant Gated Delta Net forward class `gdn.bf16.c64` on PyTorch tensors across SM100, SM103 and SM107 GPUs. Every sequence's output rows and 64-token FP32 boundary states equal those of the non-CP chunk-64 GDN prefill kernel with in-kernel Q/K L2 normalization (`eps = 1e-6`), log-domain decay gates `g`, and update gates `beta`. Decode and multi-token span calls compute row `p` from the last 64-token boundary state and the open-chunk rows cached beside the pool, issuing identical tensor-core folds and explicitly rounded scalar operations so prefill, chunked prefill, multi-token spans and single-token decode produce identical bytes regardless of batch size, sequence ordering, neighbor contents or pool slot assignment.

The numerical contract and output bytes match FlashInfer's `chunk_gated_delta_rule(..., batch_invariant=True)`. Requires CuTe DSL 4.8.0 or newer; SM107 also requires a DSL bound to a CUDA 13.4 or newer compiler. Host-visible argument, layout, device, and memory-overlap errors raise `BatchInvariantUnsupportedError` (a `ValueError` subclass) or `ImportError` / `NotImplementedError` before any kernel launches; device-only invalid slot indices, duplicate slots within a decode/span batch, or mismatched open-chunk counts on the host-read-free decode and `< 64`-token span paths write `NaN` rows for those sequences while leaving the pool untouched. Nothing falls back. `batch_invariant=True` is required: `cudnn.linear_attention.gated_delta_net` serves the other Gated Delta Net paths.

## Usage

### Pooled inference (prefill, multi-token spans, and decode)

Pass an FP32 state pool `initial_state` of shape `[slots, HV, 128, 128]` (`[V=128, K=128]` per head) addressed by int32 `state_indices` (`arange(N)` when omitted) and updated in place at 64-token chunk boundaries:

```python
import cudnn
import torch

HQ, HV, D = 4, 8, 128
pool = torch.zeros(4, HV, D, D, device="cuda", dtype=torch.float32)
slots = torch.tensor([2], device="cuda", dtype=torch.int32)

# 1. Prefill 100 tokens (commits chunk boundary at token 64; stashes open tail 64..100)
q = torch.randn(100, HQ, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(100, HQ, D, device="cuda", dtype=torch.bfloat16)
v = torch.randn(100, HV, D, device="cuda", dtype=torch.bfloat16)
g = -torch.nn.functional.softplus(torch.randn(100, HV, device="cuda") - 6.0)
beta = torch.sigmoid(torch.randn(100, HV, device="cuda"))

prefill = cudnn.ops.gated_delta_net_forward(
    q, k, v, g, beta,
    batch_invariant=True,
    initial_state=pool,
    state_indices=slots,
    cu_seqlens=torch.tensor([0, 100], device="cuda", dtype=torch.int32),
)
y_prefill = prefill["output"]  # [100, HV, 128] BF16

# 2. Single-token decode step (T == N, no prefix_lens): host-read-free and CUDA-Graph capturable
q1 = torch.randn(1, HQ, D, device="cuda", dtype=torch.bfloat16)
k1 = torch.randn(1, HQ, D, device="cuda", dtype=torch.bfloat16)
v1 = torch.randn(1, HV, D, device="cuda", dtype=torch.bfloat16)
g1 = -torch.nn.functional.softplus(torch.randn(1, HV, device="cuda") - 6.0)
b1 = torch.sigmoid(torch.randn(1, HV, device="cuda"))

step = cudnn.ops.gated_delta_net_forward(
    q1, k1, v1, g1, b1,
    batch_invariant=True,
    initial_state=pool,
    state_indices=slots,
)
y_step = step["output"]  # [1, HV, 128] BF16
```

- **Decode (`T == N` and `prefix_lens is None`).** Appends one token per sequence to its slot's open chunk; the 64th row of a chunk commits the next FP32 boundary state to `initial_state`. Reads nothing back to the host. Each sequence in a call must name a distinct in-range slot (`[0, initial_state.shape[0])`); colliding or out-of-range slots produce `NaN` rows for those sequences and leave the pool untouched.
- **Prefill (`T > N` and `prefix_lens is None`).** Starts each sequence from its slot's FP32 state as a chunk boundary (dropping any open rows in that slot). When a prefill leaves a partial tail (`seq_len % 64 != 0`), the raw tail rows are stashed beside the pool and rebuilt into cached open-chunk rows on the next eager call before decode.
- **Continued open chunks (`prefix_lens` supplied).** `prefix_lens[i]` states how many tokens of sequence `i` were consumed before this call. A sequence with `prefix_lens[i] >= 0` and `prefix_lens[i] % 64 == 0` starts from its slot's state as a chunk boundary; otherwise it continues its slot's open chunk, whose open-row count must match `prefix_lens[i] % 64`. Calls with `< 64` tokens per sequence run in a single span launch without host reads: when `T >= 64`, pass `cu_seqlens_cpu` alongside `cu_seqlens` and the eager short-span path trusts `cu_seqlens_cpu` directly without reading `cu_seqlens` back to the host; a negative or mismatched `prefix_lens`, duplicate slot, or out-of-range slot writes `NaN` output rows for that sequence while leaving the pool untouched.
- **CUDA Graph capture.** Decode steps and `< 64`-token span steps over fixed caller buffers (including omitted `state_indices` / `prefix_lens` / single-sequence `cu_seqlens`, and `int32` or `int64` device `cu_seqlens` / `prefix_lens`; multi-sequence spans inside a capture require a caller-owned device `cu_seqlens` tensor, and also require matching `cu_seqlens_cpu` when total `T >= 64`) allocate nothing and never synchronize the host. Whole-chunk prefills (`seq_len % 64 == 0`, no `prefix_lens`, with a device `cu_seqlens` tensor and matching `cu_seqlens_cpu`) are also capturable, bounding slot reads and writes to `[0, initial_state.shape[0])` on the device; callers must still keep captured `state_indices` pairwise distinct. Run one eager warmup call on the pool first, and if a prefill left an open tail in a slot (`seq_len % 64 != 0`), run the first decode/span call after that prefill eagerly so the pending tail is rebuilt before entering `torch.cuda.graph`.

### Stateless training forward and `train_states`

Omit `initial_state` to run whole sequences from the zero state in one launch without allocating or retaining a state pool. The returned rows carry no `grad_fn` (this forward-only operator has no backward of its own). Pass `train_states` (sized with `training_state_slots(seq_lens)`) to store the FP32 state each 64-token chunk starts from, in the exact `state_checkpoints` row layout consumed by `cudnn.linear_attention.ops.gated_delta_net` backward at `checkpoint_every_n_tokens=64`:

```python
from cudnn.linear_attention.batch_invariant.gdn import training_state_rows, training_state_slots

seq_lens = [65, 130]
cu = torch.tensor([0, 65, 195], device="cuda", dtype=torch.int32)
states = torch.empty(training_state_slots(seq_lens), HV, D, D, device="cuda", dtype=torch.float32)

res = cudnn.ops.gated_delta_net_forward(
    q_train, k_train, v_train, g_train, beta_train,
    batch_invariant=True,
    cu_seqlens=cu,
    train_states=states,
)
y = res["output"]
rows_per_seq = training_state_rows(seq_lens)  # [[0, 1], [2, 3, 4]]
```

## Parameters and return values

| Argument | Description |
| --- | --- |
| `q`, `k` | Contiguous 16-byte aligned BF16 `[T, HQ, 128]` on CUDA (`T >= 1`, `HQ >= 1`). |
| `v` | Contiguous 16-byte aligned BF16 `[T, HV, 128]` on the same device, with `HV % HQ == 0`. |
| `g`, `beta` | Contiguous 4-byte aligned FP32 `[T, HV]` log-domain decay gates (`alpha = exp(g)`) and update gates. |
| `scale` | Optional float attention scale; `None` or `0.0` defaults to `1 / sqrt(128)`. |
| `initial_state` | Optional contiguous 16-byte aligned FP32 state pool `[slots, HV, 128, 128]`, updated in place; must not overlap any input, metadata, `output`, or another registered pool. |
| `output_final_state` | When `True` (requires `initial_state`), include `"final_state"` (`initial_state`) in the returned `TupleDict`. |
| `cu_seqlens`, `cu_seqlens_cpu` | Optional contiguous 1-D `int32`/`int64` cumulative token offsets `[N + 1]` on device / host (`[0, T]` when both omitted; must agree when both are supplied). |
| `use_qk_l2norm_in_kernel` | Must be `True` (default). |
| `gate_domain` | Must be `"log"` (default). |
| `output` | Optional preallocated contiguous 16-byte aligned BF16 `[T, HV, 128]` output buffer; must not overlap any input, metadata, or state pool. |
| `output_state` | Optional alias check: must be `None` or `initial_state` itself. |
| `state_indices` | Optional contiguous `int32` `[N]` distinct slot indices in `[0, slots)` (`arange(N)` when omitted). |
| `prefix_lens` | Optional contiguous `int32`/`int64` `[N]` consumed token counts per sequence (requires `initial_state`). |
| `train_states` | Optional contiguous 16-byte aligned FP32 `[slots, HV, 128, 128]` chunk-start state buffer (requires `initial_state=None`; must not overlap any input, `output`, or state pool). |

Returns a `TupleDict`:
- `output`: BF16 `[T, HV, 128]`
- `final_state` (only when `output_final_state=True`): `initial_state` (`[slots, HV, 128, 128]` FP32)

## Guarantees and qualification

A Lean 4 model in `test/python/linear_attention/batch_invariant/gdn/lean/` proves chunk-boundary arithmetic, causal replay equivalence (`replay_eq_prefill`), decode-to-prefill equivalence (`decode_eq_prefill`), and pool boundary-state carry (`pool_eq_stateAfter`) under the model's explicit chunk-causality and per-row step-equivalence assumptions, while GPU numerical kernels, shared-memory / TMEM stage hand-back, pool lifecycle, and CUDA Graph capture are verified independently by the L0/L1 test suite. Device qualification is tracked in the [determinism support matrix](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).

The kernels in `python/cudnn/linear_attention/batch_invariant/gdn/` adapt FlashInfer's `flashinfer/batch_invariant/gdn/` and `flashinfer/gdn_kernels/`; see [LICENSING.md](../../../LICENSING.md).
