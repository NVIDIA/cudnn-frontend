# Vendoring record: TensorRT-LLM Blackwell CuTeDSL NVFP4 MegaMoE

- **Upstream project**: [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)
- **Source path**: `tensorrt_llm/_torch/moe/kernels/cutedsl_megamoe`
- **Base commit**: `50251c23a58de21e6a7a853007eb8ffb8255a060`
- **Local extensions**:
  - Training activation save hooks (`save_training` / `fe.training_ptrs`) to export FC1 pre-activations and quantized post-SwiGLU activations directly during the fused MegaMoE forward pass.
  - Bounded FC1 ring-space scheduling (`ring_token_blocks` / `minimum_phase_interleave_ring_token_blocks`) to cap peak intermediate FC1 activation VRAM on long-context MoE training batches.
  - Removed `remove_cutlass_symbol=True` in `one_round_router.py` and `token_comm.py` to satisfy cuDNN Frontend Rule 6.
