# Oblivious Uniform Initialization

**Experimental.** `cudnn.utils.oblivious_uniform` fills a contiguous CUDA floating-point tensor in place with uniform samples in `[low, high)` whose values are bound to logical element indices rather than CUDA thread or grid topology.

## Motivation

![Hardware-dependent baseline vs. topology-independent oblivious uniform initialization](../../images/oblivious_uniform.jpg)

CUDA initializers such as PyTorch's `Tensor.uniform_()` bind Philox subsequences to CUDA thread IDs and stride by the launch grid size. Since the grid can vary with the GPU's SM count, the same seed can produce different weights on different GPUs.

`cudnn.utils.oblivious_uniform` eliminates this dependency by deriving every element's random stream strictly from `(seed, param_id, offset + elem_index)` using Philox4x32-10:

```text
key     = (lo32(seed_u64), hi32(seed_u64))
counter = (lo32(group_u64), hi32(group_u64), lo32(param_id_u64), hi32(param_id_u64))
(r0, r1, r2, r3) = Philox4x32_10(counter, key)
```

where for global logical element index `g = offset + i`:

- **FP32 / BF16 / FP16:** `group = g >> 2`, `lane = g & 3`, `u01 = float32(r[lane] >> 8) * 2^-24`, `v = min(fma_rn_f32(u01, float32(high - low), float32(low)), max_val)`, rounded to the target dtype via IEEE-754 round-to-nearest-even.
- **FP64:** `group = g >> 1`, `lane = g & 1`, `bits53 = ((w_hi >> 11) << 32) | w_lo` (using `(r0, r1)` for `lane == 0` and `(r2, r3)` for `lane == 1`), `u01 = float64(bits53) * 2^-53`, `v = min(fma_rn_f64(u01, high - low, low), max_val)`.

Because neither `threadIdx`, `blockIdx`, `gridDim`, nor SM count enters the counter, every element is bitwise identical across GPU models, SM counts, launch grids, tensor shapes with equal `numel`, pointer alignments, and sharded `offset` splits (e.g., TP / FSDP initialization).

## Requirements

- CuTe DSL >= 4.8.0 (`nvidia-cutlass-dsl[cu13]>=4.8.0`). SM107 also requires a DSL compiler built with CUDA 13.4 or newer. Older versions decline with an `ImportError` naming the required version before importing kernel modules.
- CUDA GPU with compute capability SM80 or newer (Ampere, Ada, Hopper, Blackwell, Rubin).

## Usage

```python
import torch
import cudnn

w = torch.empty(4096, 4096, dtype=torch.bfloat16, device="cuda")
cudnn.utils.oblivious_uniform(
    w,
    low=-0.02,
    high=0.02,
    seed=1234,
    param_id="model.layers.0.self_attn.q_proj.weight",
)
```

### Sharded initialization (TP / FSDP)

```python
full = torch.empty(8192, dtype=torch.float32, device="cuda")
cudnn.utils.oblivious_uniform(full, -1.0, 1.0, seed=42, param_id="embed.weight")

shard0 = torch.empty(3000, dtype=torch.float32, device="cuda")
shard1 = torch.empty(5192, dtype=torch.float32, device="cuda")
cudnn.utils.oblivious_uniform(shard0, -1.0, 1.0, seed=42, param_id="embed.weight", offset=0)
cudnn.utils.oblivious_uniform(shard1, -1.0, 1.0, seed=42, param_id="embed.weight", offset=3000)

assert torch.equal(full, torch.cat([shard0, shard1]))
```

## Contract

- `out` must be a contiguous CUDA tensor of dtype `torch.float32`, `torch.bfloat16`, `torch.float16`, or `torch.float64`. Scalars, empty tensors and element-aligned storage offsets are supported. Negative views are rejected. The initializer fills and returns the same tensor. Use `torch.no_grad()` for parameters that require gradients and `torch.inference_mode()` for inference tensors.
- `low` and `high` must be finite, ordered and within the output dtype's finite range. The span must be finite in compute precision. FP16 and BF16 bounds are rounded through FP32 on all hosts. After conversion to the output dtype, samples lie in `[low, high)` if the bounds differ. Equal bounds produce a constant tensor.
- `seed`: 64-bit integer (`[-2^63, 2^64 - 1]`).
- `param_id`: 64-bit integer or UTF-8 string (deterministically hashed via SHA-256 first 8 bytes, little-endian).
- `offset`: Non-negative integer with `offset + out.numel() <= 2^63 - 1`.
- `stream` accepts a PyTorch CUDA stream, a driver stream or a raw handle on the output device. The default is `torch.cuda.current_stream(out.device)`. The per-thread default sentinel (2) is unsupported. The write is asynchronous. Keep the buffer alive until the write completes and order other uses on the selected stream.
- **Zero-allocation & capture-safe:** Once warmed up for `(device, dtype)`, `oblivious_uniform` performs zero device allocations, zero host-device synchronizations, and is safe inside `torch.cuda.graph` capture. One shape-generic kernel is compiled per `(device, dtype)` and persisted in the compiled plan cache.

## Statistical Distribution vs. `torch.Tensor.uniform_()`

Both `torch.Tensor.uniform_()` and `cudnn.utils.oblivious_uniform` use Philox4x32-10 and draw from `Uniform[low, high)`. Measured on 16M samples per dtype on SM100 over `[0.0, 1.0)`:

| Dtype | Implementation | Mean (ideal `0.5`) | Variance (ideal `0.08333`) | `P(x == 0.0)` | `P(x == prev(1.0))` | 2-sample KS (1M) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| FP32 | `torch.uniform_` | `0.50010` | `0.08334` | `0.000000` | `0.000000` | `D=0.0013, p=0.36` |
| FP32 | `oblivious_uniform` | `0.49996` | `0.08332` | `0.000000` | `0.000000` | — |
| FP64 | `torch.uniform_` | `0.50008` | `0.08336` | `0.000000` | `0.000000` | `D=0.0013, p=0.33` |
| FP64 | `oblivious_uniform` | `0.49997` | `0.08333` | `0.000000` | `0.000000` | — |
| FP16 | `torch.uniform_` | `0.49985` | `0.08334` | `0.000243` | `0.000489` | `D=0.0012, p=0.45` |
| FP16 | `oblivious_uniform` | `0.49996` | `0.08332` | `0.000000` | `0.000729` | — |
| BF16 | `torch.uniform_` | `0.49810` | `0.08332` | `0.001965` | `0.003887` | `D=0.0026, p=0.003` |
| BF16 | `oblivious_uniform` | `0.49995` | `0.08331` | `0.000000` | `0.005825` | — |

Values just below `1.0` round up to `1.0` over different intervals in each format. For BF16 the interval is `[1 - 2^-9, 1.0)` (`1/512 ≈ 0.195%`). For FP16 it is `[1 - 2^-12, 1.0)` (`1/4096 ≈ 0.024%`). In BF16, PyTorch wraps those values back to `low` (`0.0`), creating a `1/512` point-mass spike at `low` and shifting the mean to `~0.4981`. `oblivious_uniform` clamps them by 1 ULP to `nextafter(high, -inf)` (`0.99609375` in BF16), keeping the BF16 mean close to 0.5 (`~0.499992`). For FP32, `oblivious_uniform` uses the uniform 24-bit lattice `(u >> 8) * 2^-24` instead of `u * 2^-32`.
