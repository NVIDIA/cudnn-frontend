# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Test for SDPA with dynamic shapes and THD (Token-Head-Dimension) layout.

THD layout is a ragged/packed format where:
- Q: [total_q_tokens, num_heads, head_dim] - packed Q tensor
- K/V: can be BHSD or THD format
- O: [total_q_tokens, num_heads, head_dim] - packed output tensor

This is similar to FlashInfer's cuDNN prefill implementation.

The recommended way to run tests:
> pytest -vv -s -rA test_sdpa_dynamic_shapes.py
"""

import cudnn
import pytest
import torch
import math
from looseversion import LooseVersion
from dataclasses import dataclass
from typing import List, Optional, Tuple
from test_utils import torch_fork_set_rng

# =========================================
# Helper Functions and Data Classes
# =========================================

from enum import Enum, auto


@pytest.fixture(autouse=True)
def restore_handle_stream(cudnn_handle):
    """Tests here bind the shared cuDNN handle to PyTorch's stream; give the handle its own stream back afterwards."""
    if cudnn_handle is None:
        yield
        return
    stream = cudnn.get_stream(cudnn_handle)
    yield
    cudnn.set_stream(handle=cudnn_handle, stream=stream)


class UIDs(Enum):
    Q_UID = auto()
    K_UID = auto()
    V_UID = auto()
    O_UID = auto()
    RAGGED_Q_UID = auto()
    RAGGED_O_UID = auto()
    ACTUAL_SEQ_LENS_Q_UID = auto()
    ACTUAL_SEQ_LENS_KV_UID = auto()


@dataclass
class SDPAConfig:
    """Configuration for SDPA test."""

    batch_size: int
    num_heads_q: int
    num_heads_k: int
    num_heads_v: int
    head_dim_qk: int
    head_dim_v: int
    max_seq_len_q: int
    max_seq_len_kv: int
    dtype: torch.dtype = torch.bfloat16
    is_causal: bool = False
    attn_scale: Optional[float] = None

    def __post_init__(self):
        if self.attn_scale is None:
            self.attn_scale = 1.0 / math.sqrt(self.head_dim_qk)


def convert_to_cudnn_type(torch_type: torch.dtype) -> cudnn.data_type:
    """Convert PyTorch dtype to cuDNN data type."""
    type_map = {
        torch.float16: cudnn.data_type.HALF,
        torch.bfloat16: cudnn.data_type.BFLOAT16,
        torch.float32: cudnn.data_type.FLOAT,
        torch.int32: cudnn.data_type.INT32,
        torch.int64: cudnn.data_type.INT64,
    }
    if torch_type not in type_map:
        raise ValueError(f"Unsupported tensor data type: {torch_type}")
    return type_map[torch_type]


def generate_variable_seq_lens(
    batch_size: int,
    max_seq_len_q: int,
    max_seq_len_kv: int,
    rng: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate variable sequence lengths for Q and KV."""
    # Generate random sequence lengths, ensuring seq_len_q <= seq_len_kv
    seq_len_q = torch.randint(1, max_seq_len_q + 1, (batch_size,), generator=rng, dtype=torch.int32, device="cuda")
    seq_len_kv = torch.randint(1, max_seq_len_kv + 1, (batch_size,), generator=rng, dtype=torch.int32, device="cuda")

    # Ensure seq_len_q <= seq_len_kv for each batch
    seq_len_q = torch.minimum(seq_len_q, seq_len_kv)

    return seq_len_q, seq_len_kv


def compute_ragged_offsets(
    seq_lens: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    Compute exclusive prefix sum (ragged offsets) for THD layout.

    For THD layout, the ragged offset for batch i is the cumulative sum of
    (seq_len[0:i] * num_heads * head_dim).

    Args:
        seq_lens: [batch_size] - sequence lengths
        num_heads: number of attention heads
        head_dim: dimension per head

    Returns:
        ragged_offset: [batch_size + 1, 1, 1, 1] - exclusive prefix sum
    """
    batch_size = seq_lens.shape[0]

    # Compute element counts per batch
    elements_per_batch = seq_lens * num_heads * head_dim

    # Exclusive prefix sum: [0, elem0, elem0+elem1, ...]
    ragged_offset = torch.zeros(batch_size + 1, dtype=torch.int64, device=seq_lens.device)
    ragged_offset[1:] = torch.cumsum(elements_per_batch, dim=0)

    # Reshape to [batch_size+1, 1, 1, 1] as expected by cuDNN
    ragged_offset = ragged_offset.view(-1, 1, 1, 1)

    return ragged_offset


def create_thd_tensor(
    seq_lens: torch.Tensor,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    rng: torch.Generator,
    mean: float = 0.0,
    std: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create a THD (Token-Head-Dimension) layout tensor.

    THD layout: [total_tokens, num_heads, head_dim]
    The tensor is packed - all sequences are concatenated.

    Args:
        seq_lens: [batch_size] - sequence length per batch
        num_heads: number of attention heads
        head_dim: dimension per head
        dtype: tensor data type
        rng: random number generator
        mean: mean for random initialization
        std: std for random initialization

    Returns:
        tensor: [total_tokens, num_heads, head_dim]
        ragged_offset: [batch_size+1, 1, 1, 1]
    """
    total_tokens = int(seq_lens.sum().item())

    # Create the packed tensor
    tensor = torch.empty(total_tokens, num_heads, head_dim, dtype=dtype, device="cuda")
    tensor.normal_(mean=mean, std=std, generator=rng)

    # Compute ragged offsets
    ragged_offset = compute_ragged_offsets(seq_lens, num_heads, head_dim)

    return tensor, ragged_offset


def create_bhsd_tensor(
    batch_size: int,
    num_heads: int,
    max_seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
    rng: torch.Generator,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    """
    Create a BHSD (Batch-Head-Seq-Dim) shape tensor with BSHD strides.

    Shape: [batch_size, num_heads, max_seq_len, head_dim]
    Strides: [seq*heads*dim, dim, heads*dim, 1] (BSHD stride order)

    This is an interleaved format where memory is laid out as BSHD.

    Args:
        batch_size: batch size
        num_heads: number of attention heads
        max_seq_len: maximum sequence length
        head_dim: dimension per head
        dtype: tensor data type
        rng: random number generator
        mean: mean for random initialization
        std: std for random initialization

    Returns:
        tensor: [batch_size, num_heads, max_seq_len, head_dim] with BSHD strides
    """
    # Allocate contiguous storage in BSHD order
    total_elements = batch_size * max_seq_len * num_heads * head_dim
    storage = torch.empty(total_elements, dtype=dtype, device="cuda")
    storage.normal_(mean=mean, std=std, generator=rng)

    # Create view with BHSD shape but BSHD strides
    # Strides: [S*H*D, D, H*D, 1]
    strides = (
        max_seq_len * num_heads * head_dim,  # batch stride
        head_dim,  # head stride
        num_heads * head_dim,  # seq stride
        1,  # dim stride
    )
    tensor = torch.as_strided(storage, (batch_size, num_heads, max_seq_len, head_dim), strides)
    return tensor


def thd_to_bhsd(
    thd_tensor: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """
    Convert THD layout tensor to BHSD shape with BSHD strides (for reference computation).

    THD layout: [total_tokens, num_heads, head_dim] with strides [H*D, D, 1]
    BHSD with BSHD strides: [B, H, S, D] with strides [S*H*D, D, H*D, 1]

    Both layouts have the same underlying memory pattern per batch:
    - THD[t, h, d] -> memory[t*H*D + h*D + d]
    - BHSD[b, h, s, d] with BSHD strides -> memory[b*S*H*D + s*H*D + h*D + d]

    So within a batch, the relative offsets are identical - no transpose needed!

    Args:
        thd_tensor: [total_tokens, num_heads, head_dim]
        seq_lens: [batch_size] - sequence length per batch
        max_seq_len: maximum sequence length for padding

    Returns:
        bhsd_tensor: [batch_size, num_heads, max_seq_len, head_dim] with BSHD strides
    """
    batch_size = seq_lens.shape[0]
    _, num_heads, head_dim = thd_tensor.shape

    # Allocate storage in BSHD physical order: [B, S, H, D] contiguous
    storage = torch.zeros(batch_size, max_seq_len, num_heads, head_dim, dtype=thd_tensor.dtype, device=thd_tensor.device)

    # Copy data batch by batch using direct copy - no transpose needed!
    # THD [seq, H, D] has same memory layout as BSHD [B, S, H, D] within each batch
    offset = 0
    for i in range(batch_size):
        seq_len = int(seq_lens[i].item())
        # Direct copy: THD [seq_len, H, D] -> BSHD storage[i, :seq_len, H, D]
        storage[i, :seq_len, :, :] = thd_tensor[offset : offset + seq_len]
        offset += seq_len

    # Create BHSD view with BSHD strides from the BSHD storage
    # storage is [B, S, H, D] contiguous, we want [B, H, S, D] view
    bhsd_tensor = storage.permute(0, 2, 1, 3)  # [B, S, H, D] -> [B, H, S, D]

    return bhsd_tensor


def bhsd_to_thd(
    bhsd_tensor: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    """
    Convert BHSD shape tensor (with BSHD strides) to THD layout.

    BHSD with BSHD strides: [B, H, S, D] with strides [S*H*D, D, H*D, 1]
    THD layout: [total_tokens, num_heads, head_dim] with strides [H*D, D, 1]

    Both layouts have the same underlying memory pattern per batch - no transpose needed!

    Args:
        bhsd_tensor: [batch_size, num_heads, max_seq_len, head_dim] with BSHD strides
        seq_lens: [batch_size] - sequence length per batch

    Returns:
        thd_tensor: [total_tokens, num_heads, head_dim]
    """
    batch_size = seq_lens.shape[0]
    _, num_heads, _, head_dim = bhsd_tensor.shape
    total_tokens = int(seq_lens.sum().item())

    # Create output tensor
    thd_tensor = torch.empty(total_tokens, num_heads, head_dim, dtype=bhsd_tensor.dtype, device=bhsd_tensor.device)

    # Convert BHSD [B, H, S, D] back to BSHD view [B, S, H, D] for direct copy
    bshd_tensor = bhsd_tensor.permute(0, 2, 1, 3)  # [B, H, S, D] -> [B, S, H, D]

    # Copy data batch by batch - no transpose needed!
    # BSHD[b, s, h, d] has same memory layout as THD[t, h, d]
    offset = 0
    for i in range(batch_size):
        seq_len = int(seq_lens[i].item())
        # Direct copy: BSHD [1, seq_len, H, D] -> THD [seq_len, H, D]
        thd_tensor[offset : offset + seq_len] = bshd_tensor[i, :seq_len, :, :]
        offset += seq_len

    return thd_tensor


# =========================================
# Reference Implementation
# =========================================


def compute_sdpa_reference(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    seq_len_q: torch.Tensor,
    seq_len_kv: torch.Tensor,
    attn_scale: float,
    is_causal: bool = False,
) -> torch.Tensor:
    """
    Compute SDPA reference output in float32.

    Args:
        q_bhsd: [batch, heads_q, max_seq_q, head_dim_qk]
        k_bhsd: [batch, heads_k, max_seq_kv, head_dim_qk]
        v_bhsd: [batch, heads_v, max_seq_kv, head_dim_v]
        seq_len_q: [batch] - actual sequence lengths for Q
        seq_len_kv: [batch] - actual sequence lengths for K/V
        attn_scale: attention scaling factor
        is_causal: whether to apply causal masking

    Returns:
        o_bhsd: [batch, heads_q, max_seq_q, head_dim_v]
    """
    batch_size, num_heads_q, max_seq_q, head_dim_qk = q_bhsd.shape
    _, num_heads_k, max_seq_kv, _ = k_bhsd.shape
    _, num_heads_v, _, head_dim_v = v_bhsd.shape

    # Convert to float32 for reference computation
    q = q_bhsd.to(dtype=torch.float32)
    k = k_bhsd.to(dtype=torch.float32)
    v = v_bhsd.to(dtype=torch.float32)

    # Handle GQA/MQA by expanding K and V
    if num_heads_q != num_heads_k:
        assert num_heads_q % num_heads_k == 0, "num_heads_q must be divisible by num_heads_k"
        k = k.unsqueeze(2).expand(-1, -1, num_heads_q // num_heads_k, -1, -1)
        k = k.reshape(batch_size, num_heads_q, max_seq_kv, head_dim_qk)
    if num_heads_q != num_heads_v:
        assert num_heads_q % num_heads_v == 0, "num_heads_q must be divisible by num_heads_v"
        v = v.unsqueeze(2).expand(-1, -1, num_heads_q // num_heads_v, -1, -1)
        v = v.reshape(batch_size, num_heads_q, max_seq_kv, head_dim_v)

    # Compute attention scores: [batch, heads, seq_q, seq_kv]
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * attn_scale

    # Create padding mask
    device = q.device
    q_mask = torch.zeros(batch_size, 1, max_seq_q, 1, dtype=torch.bool, device=device)
    kv_mask = torch.zeros(batch_size, 1, 1, max_seq_kv, dtype=torch.bool, device=device)
    for i in range(batch_size):
        q_mask[i, :, seq_len_q[i] :, :] = True
        kv_mask[i, :, :, seq_len_kv[i] :] = True

    # Apply padding mask
    scores = scores.masked_fill(kv_mask, float("-inf"))

    # Apply causal mask if requested
    if is_causal:
        causal_mask = torch.ones(max_seq_q, max_seq_kv, dtype=torch.bool, device=device)
        causal_mask.triu_(diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

    # Softmax
    attn_weights = torch.softmax(scores, dim=-1)

    # Mask out padded Q positions (set to 0)
    attn_weights = attn_weights.masked_fill(q_mask, 0.0)

    # Compute output
    output = torch.einsum("bhqk,bhkd->bhqd", attn_weights, v)

    # Zero out padded positions in output
    output_mask = torch.zeros(batch_size, 1, max_seq_q, 1, dtype=torch.bool, device=device)
    for i in range(batch_size):
        output_mask[i, :, seq_len_q[i] :, :] = True
    output = output.masked_fill(output_mask, 0.0)

    return output


# =========================================
# cuDNN Graph Builder
# =========================================

graph_cache = {}


def lookup_graph_from_cache(batch_size: int, h_q: int, h_k: int, h_v: int, d_qk: int, d_v: int, max_s_kv: int, causal: bool) -> cudnn.pygraph:
    """
    Lookup a graph from the cuDNN graph cache.
    """
    key = (batch_size, h_q, h_k, h_v, d_qk, d_v, max_s_kv, causal)

    if key in graph_cache:
        return graph_cache[key]

    return None


def add_to_cudnn_graph_cache(batch_size: int, h_q: int, h_k: int, h_v: int, d_qk: int, d_v: int, max_s_kv: int, causal: bool, graph: cudnn.pygraph) -> None:
    """
    Add a graph to the cuDNN graph cache.
    """

    key = (batch_size, h_q, h_k, h_v, d_qk, d_v, max_s_kv, causal)

    graph_cache[key] = graph
    return None


def build_cudnn_sdpa_thd_graph(
    cudnn_handle,
    config: SDPAConfig,
    seq_len_q: torch.Tensor,
    seq_len_kv: torch.Tensor,
    q_ragged_offset: torch.Tensor,
    o_ragged_offset: torch.Tensor,
    q_gpu: torch.Tensor,
    k_gpu: torch.Tensor,
    v_gpu: torch.Tensor,
    o_gpu: torch.Tensor,
):
    """
    Build cuDNN graph for SDPA with THD layout for Q and O.

    Q and O are in THD (Token-Head-Dimension) ragged layout.
    K and V are in BHSD (Batch-Head-Seq-Dim) layout.
    """
    batch_size = config.batch_size
    h_q = config.num_heads_q
    h_k = config.num_heads_k
    h_v = config.num_heads_v
    d_qk = config.head_dim_qk
    d_v = config.head_dim_v
    max_s_q = config.max_seq_len_q
    max_s_kv = config.max_seq_len_kv

    cudnn_dtype = convert_to_cudnn_type(config.dtype)

    # Look up pre-built graph from cache

    graph = lookup_graph_from_cache(batch_size, h_q, h_k, h_v, d_qk, d_v, max_s_kv, config.is_causal)

    if graph is not None:
        print("Returning existing graph since it already exists")
        return graph

    # Create the graph
    graph = cudnn.pygraph(
        io_data_type=cudnn_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
        is_override_shape_enabled=True,
    )

    # Q tensor in THD layout with BHSD logical shape
    # Physical shape: [total_q_tokens, h_q, d_qk]
    # Logical shape for cuDNN: [batch, heads, max_seq_q, head_dim]
    # Stride: THD -> [h_q * d_qk, d_qk, h_q * d_qk, 1] (bshd stride order)
    q = graph.tensor(
        dim=(batch_size, h_q, max_s_q, d_qk),
        stride=(h_q * d_qk, d_qk, h_q * d_qk, 1),  # bshd stride order for THD
        data_type=cudnn_dtype,
        name="Q",
        uid=UIDs.Q_UID.value,
    )

    # Q ragged offset tensor
    q_ragged = graph.tensor(
        dim=(batch_size + 1, 1, 1, 1),
        stride=(1, 1, 1, 1),
        data_type=cudnn.data_type.INT64,
        name="Q_ragged_offset",
        uid=UIDs.RAGGED_Q_UID.value,
    )
    q.set_ragged_offset(q_ragged)

    # K tensor in BHSD layout
    k = graph.tensor(
        dim=(batch_size, h_k, max_s_kv, d_qk),
        stride=(h_k * max_s_kv * d_qk, d_qk, h_k * d_qk, 1),  # bshd stride order
        data_type=cudnn_dtype,
        name="K",
        uid=UIDs.K_UID.value,
    )

    # V tensor in BHSD layout
    v = graph.tensor(
        dim=(batch_size, h_v, max_s_kv, d_v),
        stride=(h_v * max_s_kv * d_v, d_v, h_v * d_v, 1),  # bshd stride order
        data_type=cudnn_dtype,
        name="V",
        uid=UIDs.V_UID.value,
    )

    # Sequence length tensors
    seq_len_q_tensor = graph.tensor(
        dim=(batch_size, 1, 1, 1),
        stride=(1, 1, 1, 1),
        data_type=cudnn.data_type.INT32,
        name="seq_len_q",
        uid=UIDs.ACTUAL_SEQ_LENS_Q_UID.value,
    )

    seq_len_kv_tensor = graph.tensor(
        dim=(batch_size, 1, 1, 1),
        stride=(1, 1, 1, 1),
        data_type=cudnn.data_type.INT32,
        name="seq_len_kv",
        uid=UIDs.ACTUAL_SEQ_LENS_KV_UID.value,
    )

    # Call SDPA
    o, stats = graph.sdpa(
        name="sdpa_thd",
        q=q,
        k=k,
        v=v,
        attn_scale=config.attn_scale,
        use_padding_mask=True,
        seq_len_q=seq_len_q_tensor,
        seq_len_kv=seq_len_kv_tensor,
        use_causal_mask=config.is_causal,
        generate_stats=False,
    )

    # Output tensor in THD layout
    o.set_output(True).set_dim((batch_size, h_q, max_s_q, d_v)).set_stride((h_q * d_v, d_v, h_q * d_v, 1)).set_data_type(  # bshd stride order for THD
        cudnn_dtype
    )
    o.set_uid(UIDs.O_UID.value)

    # O ragged offset tensor (reuse Q's ragged offset structure for d_qk == d_v)
    o_ragged = graph.tensor(
        dim=(batch_size + 1, 1, 1, 1),
        stride=(1, 1, 1, 1),
        data_type=cudnn.data_type.INT64,
        name="O_ragged_offset",
        uid=UIDs.RAGGED_O_UID.value,
    )
    o.set_ragged_offset(o_ragged)

    # Validate and build the graph
    try:
        graph.validate()
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"Graph not supported: {e}")
    except Exception as e:
        pytest.fail(f"Unexpected error during graph validation: {e}")

    try:
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        graph.check_support()
        graph.build_plans()
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"Graph not supported after validation: {e}")
    except Exception as e:
        pytest.fail(f"Unexpected error after graph validation: {e}")

    add_to_cudnn_graph_cache(batch_size, h_q, h_k, h_v, d_qk, d_v, max_s_kv, config.is_causal, graph)

    return graph


def execute_cudnn_sdpa_thd(
    cudnn_handle,
    config: SDPAConfig,
    q_gpu: torch.Tensor,
    k_gpu: torch.Tensor,
    v_gpu: torch.Tensor,
    seq_len_q: torch.Tensor,
    seq_len_kv: torch.Tensor,
    q_ragged_offset: torch.Tensor,
    o_ragged_offset: torch.Tensor,
) -> torch.Tensor:
    """
    Execute cuDNN SDPA with THD layout.

    Args:
        cudnn_handle: cuDNN handle
        config: SDPA configuration
        q_gpu: [total_q_tokens, num_heads_q, head_dim_qk] - Q in THD layout
        k_gpu: [batch, num_heads_k, max_seq_kv, head_dim_qk] - K in BHSD layout
        v_gpu: [batch, num_heads_v, max_seq_kv, head_dim_v] - V in BHSD layout
        seq_len_q: [batch] - actual Q sequence lengths
        seq_len_kv: [batch] - actual KV sequence lengths
        q_ragged_offset: [batch+1, 1, 1, 1] - Q ragged offsets
        o_ragged_offset: [batch+1, 1, 1, 1] - O ragged offsets

    Returns:
        o_gpu: [total_q_tokens, num_heads_q, head_dim_v] - output in THD layout
    """
    total_q_tokens = q_gpu.shape[0]

    # Allocate output tensor
    o_gpu = torch.empty(total_q_tokens, config.num_heads_q, config.head_dim_v, dtype=config.dtype, device="cuda")

    # Reshape seq_len tensors to [batch, 1, 1, 1]
    seq_len_q_4d = seq_len_q.view(-1, 1, 1, 1)
    seq_len_kv_4d = seq_len_kv.view(-1, 1, 1, 1)

    # Build the graph
    graph = build_cudnn_sdpa_thd_graph(cudnn_handle, config, seq_len_q, seq_len_kv, q_ragged_offset, o_ragged_offset, q_gpu, k_gpu, v_gpu, o_gpu)

    q_shape = [config.batch_size, config.num_heads_q, config.max_seq_len_q, config.head_dim_qk]
    o_shape = [config.batch_size, config.num_heads_q, config.max_seq_len_q, config.head_dim_v]
    # Create variant pack
    variant_pack = {
        UIDs.Q_UID.value: q_gpu,
        UIDs.RAGGED_Q_UID.value: q_ragged_offset,
        UIDs.K_UID.value: k_gpu,
        UIDs.V_UID.value: v_gpu,
        UIDs.ACTUAL_SEQ_LENS_Q_UID.value: seq_len_q_4d,
        UIDs.ACTUAL_SEQ_LENS_KV_UID.value: seq_len_kv_4d,
        UIDs.O_UID.value: o_gpu,
        UIDs.RAGGED_O_UID.value: o_ragged_offset,
    }

    # Allocate workspace
    workspace_size = graph.get_workspace_size()
    workspace = torch.empty(workspace_size, dtype=torch.uint8, device="cuda")

    # Execute
    stream = torch.cuda.current_stream().cuda_stream
    cudnn.set_stream(handle=cudnn_handle, stream=stream)
    override_uids = [
        UIDs.Q_UID.value,
        UIDs.RAGGED_Q_UID.value,
        UIDs.K_UID.value,
        UIDs.V_UID.value,
        UIDs.ACTUAL_SEQ_LENS_Q_UID.value,
        UIDs.ACTUAL_SEQ_LENS_KV_UID.value,
        UIDs.O_UID.value,
        UIDs.RAGGED_O_UID.value,
    ]
    override_shapes = [
        q_shape,
        q_ragged_offset.shape,
        k_gpu.shape,
        v_gpu.shape,
        seq_len_q_4d.shape,
        seq_len_kv_4d.shape,
        o_shape,
        o_ragged_offset.shape,
    ]
    override_strides = [
        q_gpu.stride(),
        q_ragged_offset.stride(),
        k_gpu.stride(),
        v_gpu.stride(),
        seq_len_q_4d.stride(),
        seq_len_kv_4d.stride(),
        o_gpu.stride(),
        o_ragged_offset.stride(),
    ]
    graph.execute(variant_pack, workspace, handle=cudnn_handle, override_uids=override_uids, override_shapes=override_shapes, override_strides=override_strides)
    torch.cuda.synchronize()

    return o_gpu


# =========================================
# Test Functions
# =========================================


def compare_outputs(
    output_gpu: torch.Tensor,
    output_ref: torch.Tensor,
    seq_lens: torch.Tensor,
    atol: float = 0.02,
    rtol: float = 0.02,
    tag: str = "output",
) -> int:
    """
    Compare GPU output with reference, accounting for padding.

    Returns number of mismatches.
    """
    # Convert THD output to BHSD for comparison if needed
    if output_gpu.dim() == 3:  # THD layout
        # Both should be in THD already for this comparison
        actual = output_gpu.float()
        expected = output_ref.float()
    else:
        actual = output_gpu.float()
        expected = output_ref.float()

    mismatches = torch.where(torch.isclose(actual, expected, rtol=rtol, atol=atol) == False)
    mismatch_cnt = mismatches[0].numel()

    if mismatch_cnt > 0:
        percentage = 100 * mismatch_cnt / actual.numel()
        print(f"\n{tag}: {mismatch_cnt:,} mismatches ({percentage:.2f}%)")

        # Show first few mismatches
        for idx in range(min(10, mismatch_cnt)):
            pos = tuple(m[idx].item() for m in mismatches)
            diff = actual[pos] - expected[pos]
            print(f"  idx{pos}: gpu={actual[pos]:+.6e}, ref={expected[pos]:+.6e}, diff={diff:+.2e}")
    else:
        print(f"{tag}: All values match within tolerance (atol={atol}, rtol={rtol})")

    return mismatch_cnt


@pytest.mark.L0
@torch_fork_set_rng(seed=42)
def test_sdpa_thd_dynamic_shapes(cudnn_handle):
    """Basic test for SDPA with THD layout."""
    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")

    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("SDPA with THD layout requires SM90 or higher")

    print("\n" + "=" * 80)
    print("Test: SDPA with THD layout (basic)")
    print("=" * 80)

    # Configurations
    configs = [
        SDPAConfig(
            batch_size=4,
            num_heads_q=8,
            num_heads_k=8,
            num_heads_v=8,
            head_dim_qk=128,
            head_dim_v=128,
            max_seq_len_q=256,
            max_seq_len_kv=512,
            dtype=torch.bfloat16,
            is_causal=False,
        ),
        SDPAConfig(
            batch_size=4,
            num_heads_q=8,
            num_heads_k=8,
            num_heads_v=8,
            head_dim_qk=128,
            head_dim_v=128,
            max_seq_len_q=512,
            max_seq_len_kv=512,
            dtype=torch.bfloat16,
            is_causal=False,
        ),
        SDPAConfig(
            batch_size=4,
            num_heads_q=8,
            num_heads_k=8,
            num_heads_v=8,
            head_dim_qk=128,
            head_dim_v=128,
            max_seq_len_q=384,
            max_seq_len_kv=512,
            dtype=torch.bfloat16,
            is_causal=False,
        ),
    ]

    rng = torch.Generator(device="cuda").manual_seed(42)
    for config in configs:
        print(
            f"Config: batch={config.batch_size}, h_q={config.num_heads_q}, "
            f"h_k={config.num_heads_k}, h_v={config.num_heads_v}, "
            f"d_qk={config.head_dim_qk}, d_v={config.head_dim_v}, "
            f"max_s_q={config.max_seq_len_q}, max_s_kv={config.max_seq_len_kv}"
        )

        # Generate variable sequence lengths
        seq_len_q, seq_len_kv = generate_variable_seq_lens(config.batch_size, config.max_seq_len_q, config.max_seq_len_kv, rng)
        print(f"seq_len_q: {seq_len_q.tolist()}")
        print(f"seq_len_kv: {seq_len_kv.tolist()}")

        # Create Q in THD layout
        q_thd, q_ragged_offset = create_thd_tensor(seq_len_q, config.num_heads_q, config.head_dim_qk, config.dtype, rng)
        print(f"Q shape (THD): {q_thd.shape}")

        # Create K, V in BHSD layout
        k_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_k, config.max_seq_len_kv, config.head_dim_qk, config.dtype, rng)
        v_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_v, config.max_seq_len_kv, config.head_dim_v, config.dtype, rng)
        print(f"K shape (BHSD): {k_bhsd.shape}")
        print(f"V shape (BHSD): {v_bhsd.shape}")

        # Compute O ragged offsets (same structure as Q for d_qk == d_v)
        o_ragged_offset = compute_ragged_offsets(seq_len_q, config.num_heads_q, config.head_dim_v)

        # Execute cuDNN SDPA
        print("\nExecuting cuDNN SDPA with THD layout...")
        o_thd_gpu = execute_cudnn_sdpa_thd(cudnn_handle, config, q_thd, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, q_ragged_offset, o_ragged_offset)
        print(f"Output shape (THD): {o_thd_gpu.shape}")

        # Compute reference
        print("\nComputing reference output...")
        # Convert Q from THD to BHSD for reference
        q_bhsd_ref = thd_to_bhsd(q_thd, seq_len_q, config.max_seq_len_q)

        # print(f"Q BHSD shape: {q_bhsd_ref.shape} {q_bhsd_ref[0, :, :, 0:10]}")
        # print(f"Q  THD shape: {q_thd.shape} {q_thd[0, :, 0:10]}")

        o_bhsd_ref = compute_sdpa_reference(q_bhsd_ref, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, config.attn_scale, config.is_causal)

        # Convert reference output from BHSD to THD
        o_thd_ref = bhsd_to_thd(o_bhsd_ref, seq_len_q)

        # Compare outputs
        print("\nComparing outputs...")
        err_count = compare_outputs(o_thd_gpu, o_thd_ref, seq_len_q, atol=0.02, rtol=0.02)

        if err_count > 0:
            pytest.fail(f"SDPA THD test failed with {err_count} mismatches")
        else:
            print("\n" + "=" * 80)
            print("TEST PASSED: SDPA with THD layout")
            print("=" * 80)


@pytest.mark.L0
@torch_fork_set_rng(seed=123)
def test_sdpa_thd_gqa(cudnn_handle):
    """Test SDPA with THD layout and GQA (Grouped Query Attention)."""
    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SDPA with THD layout requires SM80 or higher")

    print("\n" + "=" * 80)
    print("Test: SDPA with THD layout + GQA")
    print("=" * 80)

    # Configuration with GQA (h_q > h_k = h_v)
    config = SDPAConfig(
        batch_size=4,
        num_heads_q=8,
        num_heads_k=2,  # GQA: 4 Q heads per K head
        num_heads_v=2,
        head_dim_qk=64,
        head_dim_v=64,
        max_seq_len_q=128,
        max_seq_len_kv=256,
        dtype=torch.bfloat16,
        is_causal=False,
    )

    print(
        f"Config: batch={config.batch_size}, h_q={config.num_heads_q}, "
        f"h_k={config.num_heads_k}, h_v={config.num_heads_v}, "
        f"d_qk={config.head_dim_qk}, d_v={config.head_dim_v}"
    )

    rng = torch.Generator(device="cuda").manual_seed(123)

    # Generate variable sequence lengths
    seq_len_q, seq_len_kv = generate_variable_seq_lens(config.batch_size, config.max_seq_len_q, config.max_seq_len_kv, rng)
    print(f"seq_len_q: {seq_len_q.tolist()}")
    print(f"seq_len_kv: {seq_len_kv.tolist()}")

    # Create Q in THD layout
    q_thd, q_ragged_offset = create_thd_tensor(seq_len_q, config.num_heads_q, config.head_dim_qk, config.dtype, rng)

    # Create K, V in BHSD layout
    k_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_k, config.max_seq_len_kv, config.head_dim_qk, config.dtype, rng)
    v_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_v, config.max_seq_len_kv, config.head_dim_v, config.dtype, rng)

    # Compute O ragged offsets
    o_ragged_offset = compute_ragged_offsets(seq_len_q, config.num_heads_q, config.head_dim_v)

    # Execute cuDNN SDPA
    print("\nExecuting cuDNN SDPA with THD + GQA...")
    o_thd_gpu = execute_cudnn_sdpa_thd(cudnn_handle, config, q_thd, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, q_ragged_offset, o_ragged_offset)

    # Compute reference
    print("\nComputing reference output...")
    q_bhsd_ref = thd_to_bhsd(q_thd, seq_len_q, config.max_seq_len_q)
    o_bhsd_ref = compute_sdpa_reference(q_bhsd_ref, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, config.attn_scale, config.is_causal)
    o_thd_ref = bhsd_to_thd(o_bhsd_ref, seq_len_q)

    # Compare outputs
    print("\nComparing outputs...")
    err_count = compare_outputs(o_thd_gpu, o_thd_ref, seq_len_q, atol=0.02, rtol=0.02)

    if err_count > 0:
        pytest.fail(f"SDPA THD + GQA test failed with {err_count} mismatches")
    else:
        print("\n" + "=" * 80)
        print("TEST PASSED: SDPA with THD layout + GQA")
        print("=" * 80)


@pytest.mark.L0
@torch_fork_set_rng(seed=456)
def test_sdpa_thd_causal(cudnn_handle):
    """Test SDPA with THD layout and causal masking."""
    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SDPA with THD layout requires SM80 or higher")

    print("\n" + "=" * 80)
    print("Test: SDPA with THD layout + Causal Masking")
    print("=" * 80)

    # Configuration
    config = SDPAConfig(
        batch_size=4,
        num_heads_q=8,
        num_heads_k=8,
        num_heads_v=8,
        head_dim_qk=64,
        head_dim_v=64,
        max_seq_len_q=256,
        max_seq_len_kv=256,
        dtype=torch.bfloat16,
        is_causal=True,  # Enable causal masking
    )

    print(f"Config: batch={config.batch_size}, h_q={config.num_heads_q}, " f"is_causal={config.is_causal}")

    rng = torch.Generator(device="cuda").manual_seed(456)

    # Generate variable sequence lengths (ensure seq_len_q == seq_len_kv for causal)
    seq_len_q, seq_len_kv = generate_variable_seq_lens(config.batch_size, config.max_seq_len_q, config.max_seq_len_kv, rng)
    # For causal attention, typically s_q == s_kv
    seq_len_kv = seq_len_q.clone()

    print(f"seq_len_q: {seq_len_q.tolist()}")
    print(f"seq_len_kv: {seq_len_kv.tolist()}")

    # Create tensors
    q_thd, q_ragged_offset = create_thd_tensor(seq_len_q, config.num_heads_q, config.head_dim_qk, config.dtype, rng)
    k_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_k, config.max_seq_len_kv, config.head_dim_qk, config.dtype, rng)
    v_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_v, config.max_seq_len_kv, config.head_dim_v, config.dtype, rng)
    o_ragged_offset = compute_ragged_offsets(seq_len_q, config.num_heads_q, config.head_dim_v)

    # Execute cuDNN SDPA
    print("\nExecuting cuDNN SDPA with THD + Causal...")
    o_thd_gpu = execute_cudnn_sdpa_thd(cudnn_handle, config, q_thd, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, q_ragged_offset, o_ragged_offset)

    # Compute reference
    print("\nComputing reference output...")
    q_bhsd_ref = thd_to_bhsd(q_thd, seq_len_q, config.max_seq_len_q)
    o_bhsd_ref = compute_sdpa_reference(q_bhsd_ref, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, config.attn_scale, config.is_causal)
    o_thd_ref = bhsd_to_thd(o_bhsd_ref, seq_len_q)

    # Compare outputs
    print("\nComparing outputs...")
    err_count = compare_outputs(o_thd_gpu, o_thd_ref, seq_len_q, atol=0.02, rtol=0.02)

    if err_count > 0:
        pytest.fail(f"SDPA THD + Causal test failed with {err_count} mismatches")
    else:
        print("\n" + "=" * 80)
        print("TEST PASSED: SDPA with THD layout + Causal Masking")
        print("=" * 80)


@pytest.mark.L0
@torch_fork_set_rng(seed=789)
def test_sdpa_thd_seq1(cudnn_handle):
    """Test SDPA with THD layout for seq_len_q=1 (decode-like)."""
    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SDPA with THD layout requires SM80 or higher")

    print("\n" + "=" * 80)
    print("Test: SDPA with THD layout (seq_q=1, decode-like)")
    print("=" * 80)

    # Configuration for decode-like scenario (s_q=1)
    config = SDPAConfig(
        batch_size=8,
        num_heads_q=8,
        num_heads_k=8,
        num_heads_v=8,
        head_dim_qk=128,
        head_dim_v=128,
        max_seq_len_q=1,  # Single token query
        max_seq_len_kv=512,  # Long context
        dtype=torch.bfloat16,
        is_causal=False,
    )

    print(
        f"Config: batch={config.batch_size}, h={config.num_heads_q}, "
        f"d={config.head_dim_qk}, max_s_q={config.max_seq_len_q}, max_s_kv={config.max_seq_len_kv}"
    )

    rng = torch.Generator(device="cuda").manual_seed(789)

    # All batches have seq_len_q = 1
    seq_len_q = torch.ones(config.batch_size, dtype=torch.int32, device="cuda")
    # Variable KV lengths
    seq_len_kv = torch.randint(1, config.max_seq_len_kv + 1, (config.batch_size,), generator=rng, dtype=torch.int32, device="cuda")
    print(f"seq_len_q: {seq_len_q.tolist()}")
    print(f"seq_len_kv: {seq_len_kv.tolist()}")

    # Create tensors
    q_thd, q_ragged_offset = create_thd_tensor(seq_len_q, config.num_heads_q, config.head_dim_qk, config.dtype, rng)
    k_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_k, config.max_seq_len_kv, config.head_dim_qk, config.dtype, rng)
    v_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_v, config.max_seq_len_kv, config.head_dim_v, config.dtype, rng)
    o_ragged_offset = compute_ragged_offsets(seq_len_q, config.num_heads_q, config.head_dim_v)

    print(f"Q shape (THD): {q_thd.shape}")

    # Execute cuDNN SDPA
    print("\nExecuting cuDNN SDPA with THD (seq_q=1)...")
    o_thd_gpu = execute_cudnn_sdpa_thd(cudnn_handle, config, q_thd, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, q_ragged_offset, o_ragged_offset)

    # Compute reference
    print("\nComputing reference output...")
    q_bhsd_ref = thd_to_bhsd(q_thd, seq_len_q, config.max_seq_len_q)
    o_bhsd_ref = compute_sdpa_reference(q_bhsd_ref, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, config.attn_scale, config.is_causal)
    o_thd_ref = bhsd_to_thd(o_bhsd_ref, seq_len_q)

    # Compare outputs
    print("\nComparing outputs...")
    err_count = compare_outputs(o_thd_gpu, o_thd_ref, seq_len_q, atol=0.02, rtol=0.02)

    if err_count > 0:
        pytest.fail(f"SDPA THD seq_q=1 test failed with {err_count} mismatches")
    else:
        print("\n" + "=" * 80)
        print("TEST PASSED: SDPA with THD layout (seq_q=1)")
        print("=" * 80)


@pytest.mark.L0
@torch_fork_set_rng(seed=999)
def test_sdpa_thd_large_batch(cudnn_handle):
    """Test SDPA with THD layout with larger batch sizes."""
    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")

    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SDPA with THD layout requires SM80 or higher")

    print("\n" + "=" * 80)
    print("Test: SDPA with THD layout (large batch)")
    print("=" * 80)

    # Configuration with larger batch
    config = SDPAConfig(
        batch_size=32,
        num_heads_q=8,
        num_heads_k=2,  # GQA
        num_heads_v=2,
        head_dim_qk=128,
        head_dim_v=128,
        max_seq_len_q=512,
        max_seq_len_kv=512,
        dtype=torch.bfloat16,
        is_causal=False,
    )

    print(f"Config: batch={config.batch_size}, h_q={config.num_heads_q}, " f"h_k={config.num_heads_k}, d={config.head_dim_qk}")

    rng = torch.Generator(device="cuda").manual_seed(999)

    # Generate variable sequence lengths
    seq_len_q, seq_len_kv = generate_variable_seq_lens(config.batch_size, config.max_seq_len_q, config.max_seq_len_kv, rng)
    print(f"seq_len_q range: [{seq_len_q.min().item()}, {seq_len_q.max().item()}]")
    print(f"seq_len_kv range: [{seq_len_kv.min().item()}, {seq_len_kv.max().item()}]")
    print(f"Total Q tokens: {seq_len_q.sum().item()}")

    # Create tensors
    q_thd, q_ragged_offset = create_thd_tensor(seq_len_q, config.num_heads_q, config.head_dim_qk, config.dtype, rng)
    k_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_k, config.max_seq_len_kv, config.head_dim_qk, config.dtype, rng)
    v_bhsd = create_bhsd_tensor(config.batch_size, config.num_heads_v, config.max_seq_len_kv, config.head_dim_v, config.dtype, rng)
    o_ragged_offset = compute_ragged_offsets(seq_len_q, config.num_heads_q, config.head_dim_v)

    # Execute cuDNN SDPA
    print("\nExecuting cuDNN SDPA with THD (large batch)...")
    o_thd_gpu = execute_cudnn_sdpa_thd(cudnn_handle, config, q_thd, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, q_ragged_offset, o_ragged_offset)

    # Compute reference
    print("\nComputing reference output...")
    q_bhsd_ref = thd_to_bhsd(q_thd, seq_len_q, config.max_seq_len_q)
    o_bhsd_ref = compute_sdpa_reference(q_bhsd_ref, k_bhsd, v_bhsd, seq_len_q, seq_len_kv, config.attn_scale, config.is_causal)
    o_thd_ref = bhsd_to_thd(o_bhsd_ref, seq_len_q)

    # Compare outputs
    print("\nComparing outputs...")
    err_count = compare_outputs(o_thd_gpu, o_thd_ref, seq_len_q, atol=0.02, rtol=0.02)

    if err_count > 0:
        pytest.fail(f"SDPA THD large batch test failed with {err_count} mismatches")
    else:
        print("\n" + "=" * 80)
        print("TEST PASSED: SDPA with THD layout (large batch)")
        print("=" * 80)


# =========================================
# Main Entry Point
# =========================================


@pytest.mark.L0
def test_sdpa_thd_seq1_gqa_ragged_stats(cudnn_handle, request):
    """Ragged-offset Stats must be written for every q head at s_q=1 with GQA.

    Regression guard for the report that only the first head of each kv group
    received its LSE entry on SM90 (the other entries kept the buffer's prior
    contents).
    """
    cudnn_version = LooseVersion(cudnn.backend_version_string())
    if cudnn_version < "9.10.0":
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SDPA with THD layout requires SM80 or higher")

    b, h_q, h_kv, s_q, s_kv, d = 1, 8, 2, 1, 300, 128
    dtype = torch.bfloat16
    scale = 1.0 / math.sqrt(d)
    gen = torch.Generator(device="cuda").manual_seed(4242)
    q = torch.randn(s_q, h_q, d, device="cuda", dtype=dtype, generator=gen)
    k = torch.randn(s_kv, h_kv, d, device="cuda", dtype=dtype, generator=gen)
    v = torch.randn(s_kv, h_kv, d, device="cuda", dtype=dtype, generator=gen)
    o = torch.empty(s_q, h_q, d, device="cuda", dtype=dtype)
    stats = torch.full((s_q, h_q), float("nan"), device="cuda", dtype=torch.float32)

    seq_len_q = torch.ones(b, dtype=torch.int32, device="cuda")
    seq_len_kv = torch.full((b,), s_kv, dtype=torch.int32, device="cuda")
    q_off = compute_ragged_offsets(seq_len_q, h_q, d)
    o_off = compute_ragged_offsets(seq_len_q, h_q, d)
    kv_off = compute_ragged_offsets(seq_len_kv, h_kv, d)
    stats_off = compute_ragged_offsets(seq_len_q, h_q, 1)
    cu_seq_q = torch.zeros(b + 1, dtype=torch.int32, device="cuda")
    cu_seq_q[1:] = torch.cumsum(seq_len_q, dim=0)
    cu_seq_kv = torch.zeros(b + 1, dtype=torch.int32, device="cuda")
    cu_seq_kv[1:] = torch.cumsum(seq_len_kv, dim=0)

    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
    )
    Q = graph.tensor(dim=(b, h_q, s_q, d), stride=(h_q * d, d, h_q * d, 1), data_type=cudnn.data_type.BFLOAT16, name="Q", uid=1)
    RQ = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="RQ", uid=2)
    Q.set_ragged_offset(RQ).set_ragged_offset_multiplier(h_q * d)
    K = graph.tensor(dim=(b, h_kv, s_kv, d), stride=(h_kv * d, d, h_kv * d, 1), data_type=cudnn.data_type.BFLOAT16, name="K", uid=3)
    RK = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="RK", uid=11)
    K.set_ragged_offset(RK).set_ragged_offset_multiplier(h_kv * d)
    V = graph.tensor(dim=(b, h_kv, s_kv, d), stride=(h_kv * d, d, h_kv * d, 1), data_type=cudnn.data_type.BFLOAT16, name="V", uid=4)
    RV = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="RV", uid=12)
    V.set_ragged_offset(RV).set_ragged_offset_multiplier(h_kv * d)
    CQ = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="CQ", uid=5)
    CKV = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT32, name="CKV", uid=6)
    O, ST = graph.sdpa(
        name="sdpa_thd_gqa_stats",
        q=Q,
        k=K,
        v=V,
        attn_scale=scale,
        use_padding_mask=True,
        cu_seq_len_q=CQ,
        cu_seq_len_kv=CKV,
        generate_stats=True,
    )
    O.set_output(True).set_dim((b, h_q, s_q, d)).set_stride((h_q * d, d, h_q * d, 1)).set_data_type(cudnn.data_type.BFLOAT16).set_uid(7)
    RO = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="RO", uid=8)
    O.set_ragged_offset(RO).set_ragged_offset_multiplier(h_q * d)
    ST.set_output(True).set_dim((b, h_q, s_q, 1)).set_stride((h_q, 1, h_q, 1)).set_data_type(cudnn.data_type.FLOAT).set_uid(9)
    RS = graph.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.INT64, name="RS", uid=10)
    ST.set_ragged_offset(RS).set_ragged_offset_multiplier(h_q)

    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    graph.check_support()
    graph.build_plans()
    if cudnn_version < "9.27.0" and graph.selected_engine is None:
        request.applymarker(pytest.mark.xfail(strict=True, reason="#1083: the backend writes only the first q head of each kv group before cuDNN 9.27.0"))

    workspace = torch.empty(max(int(graph.get_workspace_size()), 1), dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    cudnn.set_stream(handle=cudnn_handle, stream=stream)
    graph.execute(
        {1: q, 2: q_off, 3: k, 4: v, 5: cu_seq_q, 6: cu_seq_kv, 7: o, 8: o_off, 9: stats, 10: stats_off, 11: kv_off, 12: kv_off},
        workspace,
    )
    torch.cuda.synchronize()

    unwritten = int(torch.isnan(stats).sum().item())
    assert unwritten == 0, f"Stats not written for {unwritten} of {stats.numel()} q-head entries"

    group = h_q // h_kv
    rows = []
    for head in range(h_q):
        kv_head = head // group
        scores = (q[:, head].float() @ k[:, kv_head].float().T) * scale
        rows.append(torch.logsumexp(scores, dim=-1))
    ref = torch.stack(rows, dim=-1)
    torch.testing.assert_close(stats, ref, rtol=2e-2, atol=2e-2)


def _thd_sink_reference_fp64(q, k, v, dout, sink, seq_lens, causal, scale):
    """Per-sequence fp64 attention with a sink logit; returns packed O and (dQ, dK, dV, dSink)."""
    h_q, h_kv = q.shape[1], k.shape[1]
    qd, kd, vd = [x.double().requires_grad_() for x in (q, k, v)]
    sd = sink.double().requires_grad_()
    outs, start = [], 0
    for n in seq_lens:
        qh = qd[start : start + n].transpose(0, 1)
        kh = kd[start : start + n].transpose(0, 1).repeat_interleave(h_q // h_kv, 0)
        vh = vd[start : start + n].transpose(0, 1).repeat_interleave(h_q // h_kv, 0)
        scores = (qh @ kh.transpose(-1, -2)) * scale
        if causal:
            keep = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()
            scores = scores.masked_fill(~keep, float("-inf"))
        scores = torch.cat((scores, sd.reshape(h_q, 1, 1).expand(h_q, n, 1)), -1)
        outs.append((scores.softmax(-1)[..., :-1] @ vh).transpose(0, 1))
        start += n
    o = torch.cat(outs, 0)
    o.backward(dout.double())
    return o.detach(), (qd.grad, kd.grad, vd.grad, sd.grad)


# The FE declines a padded Stats with ragged Q/O and a dSink output where the backend misreads it: cuDNN
# 9.26.0 <= version < 9.30.0, at any batch size (a single sequence may start at a nonzero ragged offset).
_PADDED_DSINK_DECLINE = "padded Stats and a dSink_token"
# (sequence lengths, first token): two packed sequences from token 0, or one sequence after one leading token.
_SEQS = pytest.mark.parametrize("seq_lens, origin", [([97, 117], 0), ([80], 1)], ids=["two_seqs", "one_seq_origin1"])


def _check_decline(e, stats_layout):
    """A backward decline is the FE's padded-Stats gate exactly where that gate applies, else a backend limit."""
    if _PADDED_DSINK_DECLINE in str(e):
        assert stats_layout == "padded" and 92600 <= cudnn.backend_version() < 93000, str(e)
        return
    pytest.skip(f"backward with {stats_layout} Stats is not served here: {e}")


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["padded", "ragged"])
@pytest.mark.parametrize("causal", [False, True], ids=["no_mask", "causal"])
@_SEQS
def test_sdpa_thd_bwd_dsink_matches_fp64_or_declines(cudnn_handle, stats_layout, causal, seq_lens, origin):
    """THD backward with a sink: dSink matches fp64 or the graph declines; it is never silently wrong.

    "padded" is the (B, H, S_max, 1) Stats TransformerEngine declares on SM120 for packed Q/O; "ragged" is the packed
    token-major Stats. Sequences are shorter than S_max, so with two of them the padded and packed batch offsets differ
    for the second. The single sequence starts after one leading token, so its ragged offset is nonzero too.
    """
    if cudnn.backend_version() < 92600:
        pytest.skip("ragged SDPA backward with a sink token requires cuDNN 9.26.0")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SDPA with THD layout requires SM80 or higher")

    h_q, h_kv, d, s_max = 8, 2, 64, 128
    b, total = len(seq_lens), origin + sum(seq_lens)  # total is the physical token span
    live = slice(origin, total)
    scale = d**-0.5
    gen = torch.Generator(device="cuda").manual_seed(5678)
    q = torch.randn(total, h_q, d, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25
    k = torch.randn(total, h_kv, d, device="cuda", dtype=torch.bfloat16, generator=gen)
    v = torch.randn(total, h_kv, d, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.25 + 1
    dout = torch.ones_like(q)
    sink = torch.linspace(-0.5, 0.5, h_q, device="cuda", dtype=torch.float32).view(1, h_q, 1, 1)
    o_ref, grads_ref = _thd_sink_reference_fp64(q[live], k[live], v[live], dout[live], sink, seq_lens, causal, scale)

    cu = origin + torch.tensor([0] + torch.tensor(seq_lens).cumsum(0).tolist(), device="cuda", dtype=torch.int64)
    seq_len = torch.tensor(seq_lens, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    offsets = {"q": cu * h_q * d, "kv": cu * h_kv * d, "stats": cu * h_q}
    if stats_layout == "padded":
        stats = torch.empty(b, h_q, s_max, 1, device="cuda", dtype=torch.float32)
        stats_stride = (h_q * s_max, s_max, 1, 1)
    else:
        stats = torch.empty(total, h_q, 1, device="cuda", dtype=torch.float32)
        stats_stride = (s_max * h_q, 1, h_q, 1)
    o = torch.zeros_like(q)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dsink = torch.full_like(sink, float("nan"))
    cudnn.set_stream(handle=cudnn_handle, stream=torch.cuda.current_stream().cuda_stream)

    def run(backward):
        graph = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            handle=cudnn_handle,
        )
        bindings = {}

        def tensor(data, dim, stride, dtype=cudnn.data_type.BFLOAT16, ragged=None):
            t = graph.tensor(dim=dim, stride=stride, data_type=dtype)
            if ragged is not None:
                t.set_ragged_offset(ragged)
            bindings[t] = data
            return t

        def index(data):
            dtype = cudnn.data_type.INT64 if data.dtype == torch.int64 else cudnn.data_type.INT32
            return tensor(data, (data.numel(), 1, 1, 1), (1, 1, 1, 1), dtype)

        q_off, kv_off = index(offsets["q"]), index(offsets["kv"])
        stats_off = index(offsets["stats"]) if stats_layout == "ragged" else None
        q_geom = (b, h_q, s_max, d), (s_max * h_q * d, d, h_q * d, 1)
        kv_geom = (b, h_kv, s_max, d), (s_max * h_kv * d, d, h_kv * d, 1)
        stats_geom = (b, h_q, s_max, 1), stats_stride
        Q, K, V = tensor(q, *q_geom, ragged=q_off), tensor(k, *kv_geom, ragged=kv_off), tensor(v, *kv_geom, ragged=kv_off)
        kwargs = dict(
            attn_scale=scale,
            use_padding_mask=True,
            seq_len_q=index(seq_len),
            seq_len_kv=index(seq_len),
            sink_token=tensor(sink, (1, h_q, 1, 1), (h_q, 1, 1, 1), cudnn.data_type.FLOAT),
        )
        if causal:
            kwargs["diagonal_band_right_bound"] = 0
        if not backward:
            O, ST = graph.sdpa(Q, K, V, generate_stats=True, **kwargs)
            O.set_output(True).set_dim(q_geom[0]).set_stride(q_geom[1]).set_ragged_offset(q_off)
            ST.set_output(True).set_dim(stats_geom[0]).set_stride(stats_geom[1]).set_data_type(cudnn.data_type.FLOAT)
            if stats_off is not None:
                ST.set_ragged_offset(stats_off)
            bindings[O], bindings[ST] = o, stats
        else:
            O, dO = tensor(o, *q_geom, ragged=q_off), tensor(dout, *q_geom, ragged=q_off)
            ST = tensor(stats, *stats_geom, cudnn.data_type.FLOAT, ragged=stats_off)
            kwargs["dSink_token"] = tensor(dsink, (1, h_q, 1, 1), (h_q, 1, 1, 1), cudnn.data_type.FLOAT)
            kwargs.update(max_total_seq_len_q=total, max_total_seq_len_kv=total)
            for grad, buf, geom, off in zip(
                graph.sdpa_backward(Q, K, V, O, dO, ST, **kwargs), (dq, dk, dv), (q_geom, kv_geom, kv_geom), (q_off, kv_off, kv_off)
            ):
                grad.set_output(True).set_dim(geom[0]).set_stride(geom[1]).set_ragged_offset(off)
                bindings[grad] = buf
        graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        workspace = torch.empty(max(int(graph.get_workspace_size()), 1), dtype=torch.uint8, device="cuda")
        graph.execute(bindings, workspace, handle=cudnn_handle)
        torch.cuda.synchronize()

    try:
        run(backward=False)
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"forward with {stats_layout} Stats is not served here: {e}")
    try:
        run(backward=True)
    except cudnn.cudnnGraphNotSupportedError as e:
        _check_decline(e, stats_layout)
        return

    torch.testing.assert_close(o[live].double(), o_ref, atol=2e-2, rtol=2e-2)
    for name, got, ref in zip(("dQ", "dK", "dV"), (dq, dk, dv), grads_ref[:3]):
        torch.testing.assert_close(got[live].double(), ref, atol=1e-1, rtol=5e-2, msg=lambda m, name=name: f"{name}: {m}")
    torch.testing.assert_close(dsink.double(), grads_ref[3], atol=4e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["padded", "ragged"])
@_SEQS
def test_sdpa_thd_fp8_bwd_dsink_matches_closed_form_or_declines(cudnn_handle, stats_layout, seq_lens, origin):
    """Per-tensor FP8 THD backward with a sink: dSink matches its closed form or the graph declines.

    The graph is fed FP8 O / dO and an fp64 Stats (unit descales), so the expected dSink is exact over those buffers:
    -sum over valid tokens of exp(sink - Stats) * rowsum(O * dO). S_max is 128; leading tokens before the first
    sequence belong to no sequence.
    """
    if cudnn.backend_version() < 92600:
        pytest.skip("ragged SDPA backward with a sink token requires cuDNN 9.26.0")

    h_q, h_kv, d, s_max = 8, 2, 128, 128
    b, total = len(seq_lens), origin + sum(seq_lens)  # total is the physical token span
    scale = d**-0.5
    f8 = torch.float8_e4m3fn
    gen = torch.Generator(device="cuda").manual_seed(5678)
    q = (torch.randn(total, h_q, d, device="cuda", generator=gen) * 0.5).to(f8)
    k = torch.randn(total, h_kv, d, device="cuda", generator=gen).to(f8)
    v = (torch.randn(total, h_kv, d, device="cuda", generator=gen) * 0.25 + 1).to(f8)
    sink = torch.linspace(-0.5, 0.5, h_q, device="cuda", dtype=torch.float32).view(1, h_q, 1, 1)
    cu = [origin + c for c in [0] + torch.tensor(seq_lens).cumsum(0).tolist()]

    o = torch.zeros(total, h_q, d, device="cuda", dtype=torch.float64)
    lse_rows = []
    for i, n in enumerate(seq_lens):
        rows = slice(cu[i], cu[i] + n)
        qh = q[rows].double().transpose(0, 1)
        kh, vh = [x[rows].double().transpose(0, 1).repeat_interleave(h_q // h_kv, 0) for x in (k, v)]
        scores = (qh @ kh.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~torch.ones(n, n, dtype=torch.bool, device="cuda").tril(), float("-inf"))
        scores = torch.cat((scores, sink.double().reshape(h_q, 1, 1).expand(h_q, n, 1)), -1)
        lse_rows.append(scores.logsumexp(-1))
        o[rows] = (scores.softmax(-1)[..., :-1] @ vh).transpose(0, 1)
    o = o.to(f8)
    dout = torch.ones(total, h_q, d, device="cuda").to(f8)
    delta = (o.double() * dout.double()).sum(-1)
    expected = torch.zeros(h_q, dtype=torch.float64, device="cuda")
    for i, n in enumerate(seq_lens):
        expected -= ((sink.flatten().double()[:, None] - lse_rows[i]).exp() * delta[cu[i] : cu[i] + n].T).sum(-1)

    if stats_layout == "padded":
        stats = torch.full((b, h_q, s_max, 1), float("-inf"), device="cuda")
        for i, n in enumerate(seq_lens):
            stats[i, :, :n, 0] = lse_rows[i].float()
        stats_stride = (h_q * s_max, s_max, 1, 1)
    else:
        stats = torch.full((total, h_q, 1), float("-inf"), device="cuda")
        for i, n in enumerate(seq_lens):
            stats[cu[i] : cu[i] + n, :, 0] = lse_rows[i].float().T
        stats_stride = (s_max * h_q, 1, h_q, 1)
    cu_t = torch.tensor(cu, device="cuda", dtype=torch.int64)
    dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
    dsink = torch.full_like(sink, float("nan"))

    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.FP8_E4M3,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
    )
    bindings = {}

    def tensor(data, dim, stride, dtype=cudnn.data_type.FP8_E4M3, ragged=None):
        t = graph.tensor(dim=dim, stride=stride, data_type=dtype)
        if ragged is not None:
            t.set_ragged_offset(ragged)
        bindings[t] = data
        return t

    def index(data, dtype=cudnn.data_type.INT64):
        return tensor(data, (data.numel(), 1, 1, 1), (1, 1, 1, 1), dtype)

    def unit():
        return tensor(torch.ones(1, 1, 1, 1, device="cuda"), (1, 1, 1, 1), (1, 1, 1, 1), cudnn.data_type.FLOAT)

    q_off, kv_off = index(cu_t * h_q * d), index(cu_t * h_kv * d)
    stats_off = index(cu_t * h_q) if stats_layout == "ragged" else None
    q_geom = (b, h_q, s_max, d), (s_max * h_q * d, d, h_q * d, 1)
    kv_geom = (b, h_kv, s_max, d), (s_max * h_kv * d, d, h_kv * d, 1)
    seq_len = torch.tensor(seq_lens, device="cuda", dtype=torch.int32).view(b, 1, 1, 1)
    outs = graph.sdpa_fp8_backward(
        tensor(q, *q_geom, ragged=q_off),
        tensor(k, *kv_geom, ragged=kv_off),
        tensor(v, *kv_geom, ragged=kv_off),
        tensor(o, *q_geom, ragged=q_off),
        tensor(dout, *q_geom, ragged=q_off),
        tensor(stats, (b, h_q, s_max, 1), stats_stride, cudnn.data_type.FLOAT, ragged=stats_off),
        descale_q=unit(),
        descale_k=unit(),
        descale_v=unit(),
        descale_o=unit(),
        descale_dO=unit(),
        descale_s=unit(),
        descale_dP=unit(),
        scale_s=unit(),
        scale_dQ=unit(),
        scale_dK=unit(),
        scale_dV=unit(),
        scale_dP=unit(),
        attn_scale=scale,
        use_padding_mask=True,
        seq_len_q=index(seq_len, cudnn.data_type.INT32),
        seq_len_kv=index(seq_len, cudnn.data_type.INT32),
        right_bound=0,
        max_total_seq_len_q=total,
        max_total_seq_len_kv=total,
        sink_token=tensor(sink, (1, h_q, 1, 1), (h_q, 1, 1, 1), cudnn.data_type.FLOAT),
        dSink_token=tensor(dsink, (1, h_q, 1, 1), (h_q, 1, 1, 1), cudnn.data_type.FLOAT),
    )
    for grad, buf, geom, off in zip(outs[:3], (dq, dk, dv), (q_geom, kv_geom, kv_geom), (q_off, kv_off, kv_off)):
        grad.set_output(True).set_dim(geom[0]).set_stride(geom[1]).set_ragged_offset(off).set_data_type(cudnn.data_type.FP8_E4M3)
        bindings[grad] = buf
    for amax in outs[3:]:
        amax.set_output(True).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1)).set_data_type(cudnn.data_type.FLOAT)
        bindings[amax] = torch.empty(1, 1, 1, 1, device="cuda")
    try:
        graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as e:
        _check_decline(e, stats_layout)
        return
    workspace = torch.empty(max(int(graph.get_workspace_size()), 1), dtype=torch.uint8, device="cuda")
    cudnn.set_stream(handle=cudnn_handle, stream=torch.cuda.current_stream().cuda_stream)
    graph.execute(bindings, workspace, handle=cudnn_handle)
    torch.cuda.synchronize()
    torch.testing.assert_close(dsink.flatten().double(), expected, atol=1e-2, rtol=1e-4)


@pytest.mark.L0
def test_sdpa_thd_bwd_q_stride_differs_from_dq(cudnn_handle, request):
    """THD backward with Q sliced from fused QKV storage, so Q's token stride (3 * h * d) differs from dQ's (h * d).

    Regression guard for NVIDIA/cudnn-frontend#2762: the composite backward placed the dQ accumulator with Q's
    ragged offsets, so dQ was wrong for every document after the first. Fixed in cuDNN 9.29.
    """
    if cudnn.backend_version() < 91000:
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("the packed backward with mismatched Q / dQ strides is covered on SM90 and newer")
    if cudnn.backend_version() < 92900:
        request.applymarker(pytest.mark.xfail(strict=False, reason="#2762: composite backward used Q's ragged offsets for dQ before cuDNN 9.29"))

    t, h, d = 256, 8, 128
    docs = [0, 97, 160, 256]
    b = len(docs) - 1
    s = max(end - start for start, end in zip(docs, docs[1:]))
    scale = d**-0.5
    gen = torch.Generator(device="cuda").manual_seed(2762)
    q, k, v = torch.randn(t, 3, h, d, device="cuda", dtype=torch.bfloat16, generator=gen).unbind(1)
    d_o = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16, generator=gen)
    cu_seq = torch.tensor(docs, dtype=torch.int32, device="cuda")
    seq_len = cu_seq.diff().reshape(b, 1, 1, 1).contiguous()

    # fp32 reference per document (causal): O and natural-log Stats feed the backward, gradients are the expectation.
    q_ref, k_ref, v_ref = (x.float().clone().requires_grad_() for x in (q, k, v))
    outs, lses = [], []
    for start, end in zip(docs, docs[1:]):
        qd, kd, vd = (x[start:end].transpose(0, 1) for x in (q_ref, k_ref, v_ref))
        scores = (qd @ kd.transpose(1, 2)) * scale
        n = end - start
        scores = scores.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool, device="cuda"), 1), float("-inf"))
        lses.append(torch.logsumexp(scores, -1).transpose(0, 1))
        outs.append((torch.softmax(scores, -1) @ vd).transpose(0, 1))
    o_ref = torch.cat(outs)
    o_ref.backward(d_o.float())
    o = o_ref.detach().to(torch.bfloat16).contiguous()
    stats = torch.cat(lses).detach().reshape(t, h, 1).contiguous()
    dq, dk, dv = (torch.full((t, h, d), float("nan"), device="cuda", dtype=torch.bfloat16) for _ in range(3))

    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
    )
    pack = {}
    seq = graph.tensor(name="seq_len", dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
    pack[seq] = seq_len

    def ragged(name, data, tensor=None):
        offsets = graph.tensor(name=name + "_offsets", dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        pack[offsets] = (cu_seq * data.stride(0)).to(torch.int32).contiguous()
        dim = [b, data.size(1), s, data.size(2)]
        stride = [t * data.stride(0), data.stride(1), data.stride(0), data.stride(2)]
        data_type = cudnn.data_type.FLOAT if data.dtype == torch.float32 else cudnn.data_type.BFLOAT16
        if tensor is None:
            tensor = graph.tensor(name=name, dim=dim, stride=stride, data_type=data_type)
        else:
            tensor.set_name(name).set_dim(dim).set_stride(stride).set_data_type(data_type)
        tensor.set_ragged_offset(offsets)
        pack[tensor] = data
        return tensor

    Q, K, V, O, dO, Stats = (ragged(n, x) for n, x in zip(("Q", "K", "V", "O", "dO", "Stats"), (q, k, v, o, d_o, stats)))
    grads = graph.sdpa_backward(
        name="sdpa_thd_bwd",
        q=Q,
        k=K,
        v=V,
        o=O,
        dO=dO,
        stats=Stats,
        attn_scale=scale,
        use_padding_mask=True,
        seq_len_q=seq,
        seq_len_kv=seq,
        max_total_seq_len_q=t,
        max_total_seq_len_kv=t,
        use_causal_mask=True,
    )
    for name, tensor, data in zip(("dQ", "dK", "dV"), grads, (dq, dk, dv)):
        ragged(name, data, tensor).set_output(True)

    try:
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        graph.check_support()
        graph.build_plans()
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"backward not supported here: {e}")

    workspace = torch.empty(max(int(graph.get_workspace_size()), 1), dtype=torch.uint8, device="cuda")
    cudnn.set_stream(handle=cudnn_handle, stream=torch.cuda.current_stream().cuda_stream)
    graph.execute(pack, workspace, handle=cudnn_handle)
    torch.cuda.synchronize()

    for name, got, ref in (("dQ", dq, q_ref.grad), ("dK", dk, k_ref.grad), ("dV", dv, v_ref.grad)):
        for i, (start, end) in enumerate(zip(docs, docs[1:])):
            torch.testing.assert_close(got[start:end].float(), ref[start:end], atol=5e-2, rtol=2e-2, msg=lambda m: f"{name} document {i}: {m}")


@pytest.mark.L0
@pytest.mark.parametrize("declare_totals", [False, True], ids=["implicit-totals", "declared-totals"])
@pytest.mark.parametrize(
    "h_kv, kv_grad_layout",
    [(1, "token-major"), (1, "head-major"), (1, "narrow-head-stride"), (2, "token-major"), (2, "head-major")],
)
def test_sdpa_thd_bwd_gqa_grad_layouts(cudnn_handle, h_kv, kv_grad_layout, declare_totals):
    """THD GQA / MQA backward with dK and dV packed as [tokens, h_kv, d] or [h_kv, tokens, d], on the backend's engine.

    With the heads outermost and max_total_seq_len_kv declared, the per-query-head dK / dV buffer had overlapping heads.
    So did a single KV head whose (unused) head stride is narrower than a row.
    """
    heads_outermost = kv_grad_layout == "head-major"
    if cudnn.backend_version() < 91000:
        pytest.skip("THD layout requires cuDNN 9.10.0 or higher")

    h, d, docs = 8, 64, [0, 97, 160, 256]
    t, b = docs[-1], len(docs) - 1
    s = max(end - start for start, end in zip(docs, docs[1:]))
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, d_o = (torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(2))
    k, v = (torch.randn(t, h_kv, d, device="cuda", dtype=torch.bfloat16, generator=gen) for _ in range(2))
    cu_seq = torch.tensor(docs, dtype=torch.int32, device="cuda")

    q_ref, k_ref, v_ref = (x.float().requires_grad_() for x in (q, k, v))
    outs, lses = [], []
    for start, end in zip(docs, docs[1:]):
        qd, kd, vd = (x[start:end].transpose(0, 1) for x in (q_ref, k_ref, v_ref))
        kd, vd = (x.repeat_interleave(h // h_kv, 0) for x in (kd, vd))
        scores = (qd @ kd.transpose(1, 2)) * d**-0.5
        lses.append(torch.logsumexp(scores, -1).transpose(0, 1))
        outs.append((torch.softmax(scores, -1) @ vd).transpose(0, 1))
    o_ref = torch.cat(outs)
    o_ref.backward(d_o.float())
    o = o_ref.detach().to(torch.bfloat16).contiguous()
    stats = torch.cat(lses).detach().reshape(t, h, 1).contiguous()

    graph = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        handle=cudnn_handle,
    )
    seq = graph.tensor(name="seq_len", dim=[b, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
    pack = {seq: cu_seq.diff().reshape(b, 1, 1, 1).contiguous()}

    def ragged(name, data, token_axis=0, tensor=None, head_stride=None):
        offsets = graph.tensor(name=name + "_offsets", dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32)
        pack[offsets] = (cu_seq * data.stride(token_axis)).to(torch.int32).contiguous()
        head_axis = 1 - token_axis
        dim = [b, data.size(head_axis), s, data.size(2)]
        stride = [data.numel(), head_stride or data.stride(head_axis), data.stride(token_axis), 1]
        data_type = cudnn.data_type.FLOAT if data.dtype == torch.float32 else cudnn.data_type.BFLOAT16
        if tensor is None:
            tensor = graph.tensor(name=name, dim=dim, stride=stride, data_type=data_type)
        else:
            tensor.set_name(name).set_dim(dim).set_stride(stride).set_data_type(data_type)
        tensor.set_ragged_offset(offsets)
        pack[tensor] = data
        return tensor

    Q, K, V, O, dO, Stats = (ragged(n, x) for n, x in zip(("Q", "K", "V", "O", "dO", "Stats"), (q, k, v, o, d_o, stats)))
    outputs = graph.sdpa_backward(
        name="sdpa_thd_bwd",
        q=Q,
        k=K,
        v=V,
        o=O,
        dO=dO,
        stats=Stats,
        attn_scale=d**-0.5,
        use_padding_mask=True,
        seq_len_q=seq,
        seq_len_kv=seq,
        max_total_seq_len_q=t if declare_totals else None,
        max_total_seq_len_kv=t if declare_totals else None,
    )
    kv_shape = (h_kv, t, d) if heads_outermost else (t, h_kv, d)
    dq, dk, dv = (torch.full(shape, float("nan"), device="cuda", dtype=torch.bfloat16) for shape in ((t, h, d), kv_shape, kv_shape))
    for name, tensor, data in zip(("dQ", "dK", "dV"), outputs, (dq, dk, dv)):
        is_kv = name != "dQ"
        head_stride = d // 8 if is_kv and kv_grad_layout == "narrow-head-stride" else None
        ragged(name, data, int(heads_outermost and is_kv), tensor, head_stride).set_output(True)

    try:
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        plans = [graph.get_plan_name_at_index(i) for i in range(graph.get_execution_plan_count())]
        backend_plan = next((i for i, plan in enumerate(plans) if plan.startswith("eng")), None)
        if backend_plan is None:
            pytest.skip("the backend offers no plan for this graph")
        graph.select_plan(backend_plan)
        graph.check_support()
        graph.build_plans()
    except cudnn.cudnnGraphNotSupportedError as e:
        pytest.skip(f"backward not supported here: {e}")

    workspace = torch.empty(max(int(graph.get_workspace_size()), 1), dtype=torch.uint8, device="cuda")
    cudnn.set_stream(handle=cudnn_handle, stream=torch.cuda.current_stream().cuda_stream)
    graph.execute(pack, workspace, handle=cudnn_handle)
    torch.cuda.synchronize()

    if heads_outermost:
        dk, dv = dk.transpose(0, 1), dv.transpose(0, 1)
    for name, got, ref in (("dQ", dq, q_ref.grad), ("dK", dk, k_ref.grad), ("dV", dv, v_ref.grad)):
        torch.testing.assert_close(got.float(), ref, atol=5e-2, rtol=2e-2, msg=lambda m: f"{name}: {m}")


if __name__ == "__main__":
    print("This is a pytest script.")
    print("Run with: pytest -vv -s -rA test_sdpa_dynamic_shapes.py")
