# Shared Expert GEMM (SM100 / SM107)

**This is an experimental API and subject to change.**

## Overview

Dense GEMMs of a shared expert with an optional SwiGLU epilogue, for BF16 and MXFP8 on SM100 and SM107 (Rubin). Torch tensors only.

- `cudnn.ops.shared_expert_gemm_forward`: `C = A B^T`. With `epilogue="swiglu"`, `C` is the activation `[M, N/2]` of `W1` rows interleaved in 32-column gate / up blocks, and `store_preactivation=True` also stores `H = A B^T` `[M, N]`.
- `cudnn.ops.shared_expert_gemm_dglu_backward`: dGLU of the FC1 backward. `dH [M, 2I]` from `d_act = dY W2` `[M, I]` and the forward's `H [M, 2I]`; `store_act=True` also stores the activation `[M, I]`.
- `cudnn.ops.shared_expert_gemm_workspace_size`: bytes of the caller-zeroed workspace of a scheduler.

`A` is `[M, K]` and `B` is `[N, K]`, K-major and contiguous. BF16: `torch.bfloat16`. MXFP8: `torch.float8_e4m3fn` with `torch.float8_e8m0fnu` scale factors (one per 32 elements of `K`) in the swizzled atom layout, rows padded to 128 and scale blocks to 4. Outputs are BF16.

## Schedulers

| `scheduler` | Notes |
|---|---|
| `clc` | Cluster launch control (default). |
| `static` | Static persistent schedule, MXFP8 only. |
| `counter` | Tiles are claimed from a 4-byte int32 counter in `workspace`, zeroed by the caller before the launch. |

A counter launch can be split into a base and a PDL tail on one counter, for overlap with other work on the stream: the base passes `launch_pdl_dependents_at_entry=True` and `max_active_clusters` below the device's, the tail passes `use_pdl=True` and the remaining clusters, both with the same outputs and workspace. The counter is zeroed once, before the base. `use_pdl` and `launch_pdl_dependents_at_entry` are accepted with `scheduler="counter"` only. The base issues `griddepcontrol.launch_dependents` at kernel entry, from every thread before any warp-role branch, and never waits. The tail never launches dependents and waits (`griddepcontrol.wait`) from every thread once all roles have finished, so it waits for the base only at its exit and must not read data the base writes other than the counter.

## Usage

```python
import torch
from cudnn.ops import shared_expert_gemm_forward, shared_expert_gemm_workspace_size

a = torch.randn(8192, 7168, device="cuda", dtype=torch.bfloat16)
w1 = torch.randn(4096, 7168, device="cuda", dtype=torch.bfloat16)
out = shared_expert_gemm_forward(a, w1, epilogue="swiglu", store_preactivation=True)
act, h = out

workspace = torch.zeros(shared_expert_gemm_workspace_size("counter"), dtype=torch.uint8, device="cuda")
shared_expert_gemm_forward(a, w1, workspace=workspace, scheduler="counter")
```

## Support

- SM100 and SM107; SM103 is not supported and is declined. The CuTe DSL must provide the `sm_107a` target on SM107, and its compiler must be CUDA 13.4 or newer there (the `[cu13]` flavor of the DSL under a CUDA 13 driver; the default CUDA 12 flavor is declined); otherwise the call is declined with an error naming the requirement.
- `N` of a SwiGLU GEMM is a multiple of 64; `K` of MXFP8 is a multiple of 32; data operands and outputs are contiguous and 16-byte aligned; MXFP8 scale tensors are contiguous and 32-byte aligned.
- Outputs are allocated when not passed in; pass them under CUDA graph capture. Quantized (MXFP8 or NVFP4) outputs are not produced: `C`, `H`, `dH` and the activation are BF16.
- Tile `mma_tiler_mn` defaults to `(256, 256)` with `cluster_shape_mn=(2, 1)`.
