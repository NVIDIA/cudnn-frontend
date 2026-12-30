# Batch-invariant recurrent KDA forward

These experimental `cudnn.ops` entry points accept PyTorch tensors and execute recurrent Kimi Delta Attention (class `kda.bf16.c16`) across prefill, chunked prefill, single-token decode, multi-token open-chunk extend, speculative multi-token verify/accept, and stateless training-forward checkpointing.

For fixed sequence inputs and initial state, every BF16 output row `[B, T, HV, 128]` and every FP32 boundary state `[slots, HV, 128, 128]` at a multiple of 16 tokens matches a single-sequence BT = 16 chunked prefill bit for bit, independent of batch size, neighbor sequences, batch order, or state-pool slot index.

The three forward functions require `batch_invariant=True`: `cudnn.linear_attention.kimi_delta_attention` serves the other Kimi Delta Attention paths.

| `cudnn.ops` function | Purpose |
| --- | --- |
| `kimi_delta_attention_forward` | Stateful pool prefill / decode / speculative verify (`initial_state` updated in place), or stateless whole-sequence forward (`initial_state=None`, optional `checkpoint_every_n_tokens=16`) |
| `kimi_delta_attention_extend_forward` | Append `T` tokens `[N, T, HV, 128]` to each slot's open chunk (single launch when `T < 32`) |
| `kimi_delta_attention_verify_forward` | Multi-token speculative verify of `[N, T, HV, 128]` (`1 <= T <= 16`) with rollback record |
| `kimi_delta_attention_accept_tokens` | Settle pending speculative verify on each slot keeping `num_accepted_tokens[i]` rows |
| `kimi_delta_attention_reset_state` | Reset recycled slots to chunk boundaries (required after a request shorter than 16 tokens when the initial state shares the same leading 8 FP32 values per head) |

## Fused numerical contract

All entry points execute the fused `kda.bf16.c16` term:

- **Activations**: BF16 `q, k, v, g` of shape `[B, T, H, 128]` (`HV == H`), BF16 `beta` logits of shape `[B, T, H]`. Packed variable-length calls use `B = 1` with 1-D integer `cu_seqlens` of shape `[N + 1]`.
- **Gate parameters**: FP32 `A_log` `[H]`, FP32 `dt_bias` `[H, 128]` (or `[H * 128]`), and finite negative `lower_bound` (default `-5.0`), computing `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))` in-kernel alongside Q/K L2 normalization (`eps = 1e-6`) and `sigmoid(beta)`.
- **Head counts**: Any multiple of 8 (`8, 16, 24, 32, ..., 96, ...`) or `1 .. 10` and `12`.
- **State pool**: Contiguous 16-byte-aligned FP32 `initial_state` of shape `[slots, H, 128, 128]`, addressed via int32 `ssm_state_indices` `[N]` (`arange(N)` when omitted) and updated in place at 16-token boundaries. Open-chunk intermediates live in side buffers managed per pool extent.

```python
import cudnn
import torch

H, D = 16, 128
pool = torch.zeros(4, H, D, D, device="cuda", dtype=torch.float32)
A_log = torch.zeros(H, device="cuda", dtype=torch.float32)
dt_bias = torch.zeros(H, D, device="cuda", dtype=torch.float32)

# Prefill 21 tokens into slot 2 (commits boundary at 16, caches 5 open rows)
q = torch.randn(1, 21, H, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 21, H, D, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 21, H, D, device="cuda", dtype=torch.bfloat16)
g = torch.randn(1, 21, H, D, device="cuda", dtype=torch.bfloat16)
beta = torch.randn(1, 21, H, device="cuda", dtype=torch.bfloat16)
slots = torch.tensor([2], device="cuda", dtype=torch.int32)
cu = torch.tensor([0, 21], device="cuda", dtype=torch.int64)

prefill_out, _ = cudnn.ops.kimi_delta_attention_forward(
    q, k, v, g, beta,
    batch_invariant=True,
    A_log=A_log,
    dt_bias=dt_bias,
    lower_bound=-5.0,
    initial_state=pool,
    cu_seqlens=cu,
    ssm_state_indices=slots,
    output_final_state=True,
)

# Single-token decode step (CUDA-graph capturable after one eager warmup call)
step_out, _ = cudnn.ops.kimi_delta_attention_forward(
    q[:, :1], k[:, :1], v[:, :1], g[:, :1], beta[:, :1],
    batch_invariant=True,
    A_log=A_log,
    dt_bias=dt_bias,
    lower_bound=-5.0,
    initial_state=pool,
    ssm_state_indices=slots,
)
```

## Host offsets and slots

For eager prefill and decode on a state pool, pass offsets and slot IDs already available on the CPU to `cudnn.ops.kimi_delta_attention_forward`. This avoids reading those values back from CUDA. Each argument accepts a 1-D int32 or int64 CPU tensor, a list of Python integers, or a tuple of Python integers.

- `cu_seqlens_host` partitions packed inputs with batch size 1 into N nonempty sequences. Its N + 1 entries must increase strictly from zero to the total token count.
- `ssm_state_indices_host` selects N distinct slots in the pool. It also works for unpacked inputs. Omitting both slot arguments selects slots 0 through N − 1.

Each host argument can replace its device counterpart. When both are supplied, the device tensor must still have the expected shape, dtype and device. The host values determine the result even if the device values differ. For example, `cu_seqlens_host=[0, 15, 32]` and `ssm_state_indices_host=[3, 1]` send the first 15 packed tokens to slot 3 and the remaining 17 to slot 1.

Stateless forward, speculative verification and CUDA graph capture ignore `cu_seqlens_host` when `cu_seqlens` is supplied. They reject host-only offsets and any `ssm_state_indices_host`. Warm the pool before capturing decode. Run pool prefill eagerly.

## Stateless training forward and checkpoints

When `initial_state=None`, every sequence runs from the zero state through the pinned BT = 16 prefill kernel and returns `TupleDict(output=..., final_state=None)`. Passing `checkpoint_every_n_tokens=16` additionally writes the state before each started 16-token chunk (BF16 by default, or matching a preallocated BF16/FP32 `state_checkpoints` tensor) and returns `TupleDict(output=..., final_state=None, state_checkpoints=...)`. Backward gradients are not provided by this rollout class.

## Device requirements

The kernels target SM100, SM103, and SM107 with CuTe DSL 4.8.0 or newer (`SM107` requires a DSL built with CUDA 13.4 or newer). Unsupported arguments or devices raise `ValueError` / `NotImplementedError` / `ImportError` without falling back. Device qualification is tracked in the [determinism support table](/operations/determinism) ([GitHub](https://github.com/NVIDIA/cudnn-frontend/blob/develop/docs/operations/determinism.md)).
