# DeCo Attention (SM100 / SM103)

**This is an experimental API and subject to change. Optimization is in progress, and the numerics are
approximate.** The op is frontend-only: it is not part of the graph API and is not used by any SDPA engine.

## Overview

DeCo attention is low-precision, non-causal attention that follows the DeCo-Attention recipe (arXiv 2611.32035).
Q and K are rotated, quantized to NVFP4, and extended by compensation channels that carry their first-order rounding
error. P is rounded to E4M3 and multiplied with an E4M3 V:

```text
Q_r, K_r     = Q @ H, K @ H                     # H: fixed sign-randomized 128 x 128 Hadamard matrix
Q_4, K_4     = nvfp4(Q_r), nvfp4(K_r)           # E2M1 values, one E4M3 scale per 16 channels
U            = top-32 eigenvectors of a token sample's Gram matrix of [Q_r; K_r] (per head)
Q'           = [Q_4, nvfp4((Q_r - Q_4) U), nvfp4(Q_4 U)] * (softmax_scale * log2 e)     # 192 channels
K'           = [K_4, nvfp4(K_4 U),         nvfp4((K_r - K_4) U)]
O            = softmax2(Q' K'^T) @ e4m3(V)      # P rounded to E4M3; row sums taken from the rounded P
```

Two functions run it:

- `cudnn.ops.deco_attention_prepare_forward` builds the operands from BF16 Q, K, V in PyTorch (several kernels).
- `cudnn.ops.deco_attention_forward` runs the attention kernel, a CuTe DSL kernel on the FROST tile library.

The kernel adopts ideas from TensorRT-LLM's DeCo attention kernel: the (2, 1) cluster that loads each K/V tile once
and multicasts it to both CTAs, the QK descriptors built before the S-free wait (SM103), the untimed `try_wait` loop
at the pipeline waits and the `FMNMX` row max (SM100).

## Usage

```python
import torch
from cudnn import ops

q, k, v = (torch.randn(1, 16384, 24, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
prep = ops.deco_attention_prepare_forward(q, k, v)   # q_packed, k_packed, sf_q, sf_k, v_fp8
o = ops.deco_attention_forward(*prep)["o"]          # BF16 [1, 16384, 24, 128]
```

`deco_attention_forward` can be captured in a CUDA graph. The prepare step synchronizes inside `torch.linalg.eigh`.

## Tensors

| Name | Shape | Dtype | Notes |
| --- | --- | --- | --- |
| `q`, `k`, `v` (prepare input) | [B, S, H, 128] | BF16 | Same shape for all three: no GQA |
| `q_packed`, `k_packed` | [B, H, S, 128] | uint8 | Two E2M1 codes per byte; bytes 96 to 127 of a row are zero |
| `sf_q`, `sf_k` | [B, H, S, 12] | uint8 | UE4M3 scale per 16 channels, F8_128x4 order within each head |
| `v_fp8` | [B, H, S, 128] | float8_e4m3fn | V cast to E4M3, saturating at +-448 |
| `o` (output, or `out=`) | [B, S, H, 128] | BF16 | Contiguous |

`deco_attention_forward(q_packed, k_packed, sf_q, sf_k, v_fp8, *, out=None, stream=None)` launches on `stream`, or on
the current PyTorch stream of the operands' device when `stream` is None. It returns a `TupleDict` with key `o`.

## Constraints

- GPUs: SM100 (B200) and SM103 (B300). Other GPUs raise `NotImplementedError`.
- Head dimension 128, equal Q and K/V head counts, no mask (non-causal), no LSE output.
- S must be a multiple of 128, and ceil(S / 256) must be even: a cluster pairs two 256-row query units of a head.
- Q and K sequence lengths are equal.
- Every operand and `out` is contiguous and starts on a 16-byte boundary; other inputs raise `ValueError`.

## Numerics

Accuracy is set by the recipe, not by the kernel. Measured against FP32 attention on BF16 inputs (S = 4096, two
heads), the relative L2 error is about 0.13 for Gaussian inputs, 0.12 with outlier channels, and 0.28 for inputs
scaled by 2. TensorRT-LLM's DeCo kernel shows the same errors. Against FP32 attention over its own dequantized
operands the kernel's error is 0.03 or less, from rounding P to E4M3.

Each output is bitwise repeatable and independent of the other sequences in the batch (see
[determinism](../determinism.md)).

## Status

At B = 1 with S x H of 16384 x 24, 32768 x 24 and 75648 x 40, the attention kernel runs within about 2% of
TensorRT-LLM's DeCo attention kernel on B200 and B300. It is faster in some regimes and slower in others. The
prepare step is a PyTorch reference implementation, not a fused kernel.
