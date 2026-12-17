# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cudnn
import torch
import math
import time

# fmt: off

def note_frost_routing(graph, label="graph"):
    """Tally which engine serves this built graph ("frost:<engine>" vs
    "native:<label>") in frost_routing.

    Which entry of the ranked plan list runs resolves at build_plans(), so call
    this AFTER it: graph.selected_engine is the python engine that serves the
    graph, or None for the cuDNN backend. conftest.py prints the aggregate at
    the end of the run so the FROST-vs-native split stays visible while ops
    transition to FROST. Also print the selected backend plan name so a failed
    test identifies the native engine and knobs, not only the forward route.
    """
    import frost_routing

    engine = getattr(graph, "selected_engine", None)
    if engine is not None:
        # The selected plan's knobs alongside the engine: a test that pins a
        # kernel FLAVOR behind a knob (the d128 decode tile is TILE_CGA_M=1 on
        # sdpa_fwd_prefill_sm100) reads frost_routing.LAST_PLAN after exec_sdpa.
        cfg = getattr(graph, "_selected_plan_config", None)
        knobs = getattr(cfg, "knobs", None)
        print(f"@@@@ {label} graph: python engine '{engine.name}' serves this graph" + (f" with knobs {knobs}" if knobs is not None else ""))
        frost_routing.note(f"frost:{engine.name}")
        frost_routing.LAST_PLAN = (engine.name, knobs)
        # One engine row can lower onto several kernel templates (the SM100
        # d256 flavor: decode_d256_f16 for decode-shaped graphs, the prefill
        # tile otherwise); the executor names the one that serves this plan.
        template = _kernel_template_of(graph)
        if template:
            frost_routing.note(f"frost:{engine.name}:{template}")
        # ... and the softmax arms that template compiled (f32 / f16 exponent, pre-folded scale, fused
        # shift+convert), so a lever sweep can assert the arm it asked for is the one that ran.
        arms = _softmax_arms_of(graph)
        if arms:
            frost_routing.note(f"frost:{engine.name}:arms={arms}")
        frost_routing.LAST_ARMS = arms
    else:
        index = getattr(graph, "_plan_index", None)
        if index is not None:
            name = graph.get_plan_name_at_index(index)
            print(f"@@@@ {label} graph: native plan '{name}' serves this graph")
        frost_routing.note(f"native:{label}")
        frost_routing.LAST_PLAN = (None, None)
        frost_routing.LAST_ARMS = None


def _softmax_arms_of(graph):
    """The softmax-arm tag of the selected FROST plan (``softmax_arms`` on the compiled executor, set by
    engines.lower_dsl_prefill from api_dsl.softmax_arms_of), or None."""
    plans = getattr(graph, "_compiled_plans", None) or {}
    plan = plans.get(getattr(graph, "_plan_index", None))
    return getattr(getattr(plan, "_compiled", None), "softmax_arms", None)


def _kernel_template_of(graph):
    """The template file stem serving the selected FROST plan (``kernel_template``
    on the compiled executor, set by engines.lower_dsl_prefill), or None."""
    plans = getattr(graph, "_compiled_plans", None) or {}
    plan = plans.get(getattr(graph, "_plan_index", None))
    return getattr(getattr(plan, "_compiled", None), "kernel_template", None)

def fill_sparse_small_int(tensor, rng, sparsity=0.8, abs_max=2):
    """
    Fill tensor with sparse small integers for better low-precision testing.

    Using sparse integers instead of uniform/normal distributions:
    - Reduces averaging effect in large multiply-add operations
    - Uses exactly representable values in FP8/FP16/BF16
    - Makes numerical errors easier to diagnose

    Args:
        tensor: Tensor to fill (modified in-place)
        rng: torch.Generator for deterministic pseudo-random generation
        sparsity: Fraction of zeros (0.8 = 80% zeros). Range [0, 1).
        abs_max: Maximum absolute value. Fills with integers in [-abs_max, abs_max].

    Returns:
        The filled tensor (same object, modified in-place)
    """
    assert 0 <= sparsity < 1, f"sparsity must be in [0, 1), got {sparsity}"
    assert abs_max >= 1, f"abs_max must be >= 1, got {abs_max}"

    # Fill with random integers from [-abs_max, abs_max] inclusive
    # random_ is [low, high) so we use abs_max + 1
    tensor.random_(-abs_max, abs_max + 1, generator=rng)

    # Zero out sparsity fraction
    if sparsity > 0:
        mask = torch.empty(tensor.shape, device=tensor.device, dtype=torch.float32)
        mask.uniform_(generator=rng)
        tensor[mask < sparsity] = 0

    return tensor

def inject_negative_score_rows(q, k, rng, *, attn_scale, k_shift=2, target=-200.0, row_fraction=1 / 16, head_axis=1, valid_rows=None):
    """
    Overwrite a random subset of q rows (at least one) so their attention
    scores against every k row are deeply negative — below the fp32 exp
    underflow cliff (score < ~-87) — while keeping every value exactly
    representable in all tested dtypes.

    Real models (e.g. Qwen2.5) routinely produce heads whose entire score row
    is < -100. Sparse-small-int test data concentrates scores near 0 and never
    reaches that regime, which let a masking-order bug in the decode softmax
    (row max taken over unmasked oob kv columns) ship undetected: with all
    valid scores negative, an oob score of 0 poisons the max and every valid
    probability underflows to exactly 0 (pytorch/pytorch#193893).

    Mechanism: draw a random +-1 direction u of length d; shift all of k by
    +k_shift*u and set each selected q row to -m*u, with m a power of two
    sized so the mean score -m*k_shift*d*attn_scale lands near `target`.
    Powers of two and |k| <= abs_max + k_shift stay exact in fp8 e4m3/e5m2,
    fp16, bf16 and fp32, preserving the suite's exact-arithmetic philosophy.
    (Rows that are subsequently RoPE-rotated lose the guarantee — the
    rotation mixes u across positions — which is fine: the data stays valid,
    those tests just may not exercise the negative regime.)

    GQA/MQA: inject only into the first q-head of each kv-head group — otherwise the large
    u-aligned dK/dV partials cancel in the cross-head reduce, amplifying its staging rounding.

    Args:
        q, k: tensors whose innermost dim is d; a "row" is one index of
            q.shape[:-1] (works for bhsd, bshd and packed thd layouts alike).
        rng: torch.Generator on q's device.
        attn_scale: the attention scale the test will use, so the injected
            magnitude lands past the underflow cliff after scaling.
        k_shift: integer amplitude of the common k component.
        target: desired post-scale score for the selected rows.
        row_fraction: fraction of eligible q rows to overwrite (min 1 row).
        head_axis: which dim of q/k is the head (1 for bhsd/thd, 2 for bshd).
        valid_rows: optional bool tensor of shape q.shape[:-1]; restricts
            sampling to True rows (e.g. rows a padded layout actually uses).
    """
    d = q.shape[-1]
    assert k.shape[-1] == d
    u = (torch.randint(0, 2, (d,), generator=rng, device=q.device, dtype=torch.int64) * 2 - 1).to(torch.float32)
    m = 2.0 ** math.ceil(math.log2(max(8.0, abs(target) / (k_shift * d * attn_scale))))
    k.add_((k_shift * u).to(k.dtype))
    lead = q.shape[:-1]
    n_rows = math.prod(lead)
    rows = torch.arange(n_rows, device=q.device)
    if valid_rows is not None:
        rows = rows[valid_rows.reshape(-1)]
    heads_per_group = q.shape[head_axis] // max(1, k.shape[head_axis])
    if heads_per_group > 1:
        rows = rows[torch.unravel_index(rows, lead)[head_axis] % heads_per_group == 0]
    count = max(1, int(rows.numel() * row_fraction))
    sel = rows[torch.randperm(rows.numel(), generator=rng, device=q.device)[:count]]
    q[torch.unravel_index(sel, lead)] = (-m * u).to(q.dtype)

def create_sparse_int_tensor(shape, dtype, rng, *, device='cuda', sparsity=0.8, abs_max=2, memory_format=None):
    """
    Create a tensor filled with sparse small integers.

    Args:
        shape: Tensor shape (tuple or list)
        dtype: PyTorch dtype
        rng: torch.Generator for deterministic pseudo-random generation
        device: Device to create tensor on (default 'cuda')
        sparsity: Fraction of zeros (0.8 = 80% zeros). Range [0, 1).
        abs_max: Maximum absolute value. Fills with integers in [-abs_max, abs_max].
        memory_format: Optional memory format (e.g., torch.channels_last)

    Returns:
        Tensor filled with sparse small integers
    """
    tensor = torch.empty(shape, device=device, dtype=dtype)
    if memory_format is not None:
        tensor = tensor.to(memory_format=memory_format)
    fill_sparse_small_int(tensor, rng, sparsity=sparsity, abs_max=abs_max)
    return tensor

def print_tensor_stats(tensor, tag=None):
    """Print hash and statistics of a tensor's contents.

    Prints hash (for determinism verification) and element statistics
    (zeros, NaNs, +Inf, -Inf counts).

    Args:
        tensor: PyTorch tensor (can be on GPU or CPU)
        tag: Optional name/tag for the tensor (used in print output)

    Returns:
        Hash value as uint64
    """
    if tensor is None:
        return None

    t = tensor.contiguous()
    numel = t.numel()

    # Compute hash using torch.hash_tensor (fast GPU operation)
    # FP8 / packed FP4 / UE8M0 byte types are not supported by hash_tensor (nor
    # by the statistics below): hash and count them as raw bytes.
    if t.element_size() == 1 and t.dtype not in (torch.int8, torch.uint8, torch.bool):
        t = t.view(torch.int8)
    hash_value = torch.hash_tensor(t)

    # Compute statistics (all GPU operations)
    num_zeros = numel - torch.count_nonzero(t).item()
    if torch.is_floating_point(t):
        num_nans = torch.isnan(t).sum().item()
        num_pos_inf = torch.eq(t, float('inf')).sum().item()
        num_neg_inf = torch.eq(t, float('-inf')).sum().item()
    else:
        num_nans = num_pos_inf = num_neg_inf = 0

    if tag is not None:
        def fmt(count):
            pct = 100 * count / numel if numel > 0 else 0
            return f"{count:,} ({pct:.0f}%)" if count > 0 else "0"
        num_infs = num_pos_inf + num_neg_inf
        stats = f"elems={numel:,}, zeros={fmt(num_zeros)}, NaNs={fmt(num_nans)}, Infs={fmt(num_infs)}"
        print(f"%%%% {tag}: hash=0x{hash_value.item() >> 32:08X}, {stats}")

    return hash_value.item()

def compare_tensors(actual: torch.Tensor, expected: torch.Tensor,
                    rtol: float = 1e-2, atol: float = 1e-2,
                    num_diffs: int = 10):
    """Compare two tensors and return detailed comparison results.

    Args:
        actual: The tensor to check (e.g., cuDNN output)
        expected: The reference tensor (e.g., PyTorch reference)
        rtol: Relative tolerance
        atol: Absolute tolerance
        num_diffs: Number of mismatches to show in detail

    Returns:
        Tuple of (passed: bool, num_mismatches: int, message: str)
        - passed: True if all elements are within tolerance
        - num_mismatches: Number of elements that failed tolerance check
        - message: Detailed comparison info including max_diff, mean_diff, etc.
    """
    if expected.shape != actual.shape:
        return False, -1, f"Shape mismatch: actual={actual.shape}, expected={expected.shape}"

    # Convert to float32 for comparison
    actual_f = actual.to(torch.float32).contiguous()
    expected_f = expected.to(torch.float32).contiguous()

    # Compute differences
    diff = torch.abs(actual_f - expected_f)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    # Relative difference (avoid division by zero)
    denom = torch.maximum(torch.abs(expected_f), torch.tensor(1e-6, device=actual.device))
    rel_diff = diff / denom
    max_rel_diff = rel_diff.max().item()

    # Find mismatches using combined tolerance: |actual - expected| > atol + rtol * |expected|
    tol = atol + rtol * torch.abs(expected_f)
    mismatch_mask = diff > tol
    mismatch_indices = torch.nonzero(mismatch_mask)
    num_mismatches = mismatch_indices.shape[0]

    passed = num_mismatches == 0
    stats = f"max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}, max_rel_diff={max_rel_diff:.2e}"

    if passed:
        return True, 0, stats
    else:
        total_elements = actual.numel()
        pct = 100.0 * num_mismatches / total_elements
        msg = f"MISMATCH: {num_mismatches:,} of {total_elements:,} elements ({pct:.2f}%) differ\n"
        msg += f"  {stats}\n"

        for i in range(min(num_diffs, num_mismatches)):
            idx = tuple(mismatch_indices[i].tolist())
            act_val = actual_f[idx].item()
            exp_val = expected_f[idx].item()
            d = diff[idx].item()
            t = tol[idx].item()
            msg += f"  [{idx}]: actual={act_val:+.6e}, expected={exp_val:+.6e}, diff={d:.2e}, tol={t:.2e}\n"

        return False, num_mismatches, msg

def get_fp8_largest_po2(dtype: torch.dtype):
    if dtype == torch.float8_e4m3fn:
        return 128.0
    elif dtype == torch.float8_e5m2:
        return 32768.0
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

def get_fp8_scale_factor(amax: float, dtype: torch.dtype, fudge_factor: float = 0.25, epsilon = 0.0625):
    if dtype == torch.float16 or dtype == torch.bfloat16:
        return 1.0
    po2_next = 2 ** math.ceil(math.log2(max(amax, epsilon)))
    return get_fp8_largest_po2(dtype) / po2_next * fudge_factor

def get_fp8_descale_factor(amax: float, dtype: torch.dtype, fudge_factor: float = 0.25, epsilon = 0.0625):
    return 1.0 / get_fp8_scale_factor(amax, dtype, fudge_factor, epsilon)

def compute_total_elems(shape, strides):
    """Compute total element count (max offset + 1) from shape and strides."""
    return sum((s - 1) * st for s, st in zip(shape, strides)) + 1

def convert_to_cudnn_type(torch_type):
    if torch_type == torch.float16:
        return cudnn.data_type.HALF
    elif torch_type == torch.bfloat16:
        return cudnn.data_type.BFLOAT16
    elif torch_type == torch.float32:
        return cudnn.data_type.FLOAT
    elif torch_type == torch.int32:
        return cudnn.data_type.INT32
    elif torch_type == torch.int64:
        return cudnn.data_type.INT64
    elif torch_type == torch.float8_e4m3fn:
        return cudnn.data_type.FP8_E4M3
    elif torch_type == torch.float8_e5m2:
        return cudnn.data_type.FP8_E5M2
    else:
        assert False, "unsupported tensor data type"

def alloc_tensor(shape, data_type, *, elems=None, strides=None, rng=None, mean=0.1, std=0.1, margins=512, sparse_int=True, sparsity=0.8, abs_max=2):
    """
    Allocate a tensor with optional random initialization.

    Args:
        shape: Tensor shape
        data_type: PyTorch dtype
        elems: Number of elements (computed from shape/strides if not provided)
        strides: Custom strides (contiguous if not provided)
        rng: torch.Generator for random initialization. If None, tensor is not initialized.
        mean, std: Parameters for normal distribution (only used if sparse_int=False)
        margins: Safety margins for detecting buffer overruns
        sparse_int: If True, use sparse small integers. If False, use normal distribution.
        sparsity: Fraction of zeros when using sparse_int (default 0.8 = 80% zeros)
        abs_max: Maximum absolute value when using sparse_int (default 2, gives [-2, 2])

    Returns:
        (tensor, sepbuf, rawbuf) tuple for boundary checking
    """
    if strides is None:
        # Compute default contiguous strides
        if hasattr(shape, '__iter__'):
            strides = []
            prod = 1
            for dim in reversed(shape):
                strides.insert(0, prod)
                prod *= int(dim)
            if elems is None:
                elems = prod
        else:
            if elems is None:
                elems = int(shape)
            strides = (1,)
            shape = (shape,)
    elif elems is None:
        elems = compute_total_elems(shape, strides)

    assert margins >= 0 and type(margins) == int, "wrong input"

    rawbuf = torch.empty(elems+2*margins, dtype=data_type, device="cuda")
    if torch.is_floating_point(rawbuf):
        rawbuf.fill_(float('nan'))
    else:
        rawbuf.fill_(-1)

    tensor = torch.as_strided(rawbuf, shape, strides, storage_offset=margins)
    sepbuf = (torch.as_strided(rawbuf, (2, margins), (elems+margins, 1), storage_offset=0) if margins > 0 else None)

    if rng is not None:
        if sparse_int:
            fill_sparse_small_int(tensor, rng, sparsity=sparsity, abs_max=abs_max)
        else:
            tensor.normal_(mean=mean, std=std, generator=rng)

    if math.prod(shape) == elems:
        rawbuf = None

    return tensor, sepbuf, rawbuf

def prefix_sum(t):
    t = t.flatten()
    return torch.cat((torch.zeros(1, dtype=t.dtype, device=t.device), torch.cumsum(t, dim=0)))

def convert_packed_to_uniform(packed_tensor, seq_len, s_max, fill_value=0, origins=None):
    assert packed_tensor.dim() == 3
    t, h, d = packed_tensor.size()
    seq_len = seq_len.flatten()
    b = seq_len.size(0)

    uniform_tensor = torch.full((b, s_max, h, d), fill_value, dtype=packed_tensor.dtype, device=packed_tensor.device)

    t_idx = 0
    for bi, s in enumerate(seq_len):
        if origins is not None:
            t_idx = origins[bi]
        uniform_tensor[bi, 0:s, :, :] = packed_tensor[t_idx : t_idx + s, :, :]
        t_idx += s

    uniform_tensor = torch.einsum("bshd->bhsd", uniform_tensor)
    return uniform_tensor

def convert_uniform_to_packed(uniform_tensor, seq_len, max_t, origins=None):
    assert uniform_tensor.dim() == 4
    uniform_tensor = torch.einsum("bhsd->bshd", uniform_tensor)
    b, s, h, d = uniform_tensor.size()
    seq_len = seq_len.flatten()
    assert seq_len.size(0) == b
    packed_tensor = torch.full((max_t, h, d), float('nan'), dtype=uniform_tensor.dtype, device=uniform_tensor.device)

    t_idx = 0
    for bi, s_len in enumerate(seq_len):
        if origins is not None:
            t_idx = origins[bi]
        packed_tensor[t_idx : t_idx + s_len, :, :] = uniform_tensor[bi, 0:s_len, :, :]
        t_idx += s_len

    return packed_tensor

def ragged_live_rows(seq_len, capacity, origins=None, *, device=None):
    """Rows containing logical tokens; interior storage gaps are not live tokens."""
    live = torch.zeros(capacity, dtype=torch.bool, device=device)
    start = 0
    for index, length in enumerate(seq_len):
        if origins is not None:
            start = origins[index]
        live[start : start + length] = True
        start += length
    return live

def create_container_and_page_table(tensor, block_size, seq_lens=None, layout="hnd", first_keys=None, tail_lens=None):
    """Carve the dense (B, H, S, D) ``tensor`` into K/V page pools plus an INT32 block table.

    ``layout``: "hnd" (default) = [pages, H, page, D] contiguous; "nhd" = the same (pages, H, page, D)
    logical dims over [pages, page, H, D] physical storage, declared through its real strides (the
    token-major pool layout serving frameworks also hand over).
    ``seq_lens``: opt-in dead-page poison (mirrors sdpa.fp8.create_paged_container_and_block_table):
    every page no per-batch length reaches is NaN-filled, so an engine that dereferences a dead
    table slot poisons its O.  FROST paged kernels issue a TMA-OOB page -1 there, and the cuDNN backend
    does not read a dead slot either (cc 10.7, cuDNN 9.26 / 9.27: identical O with and without the
    poison), so the paged THD + sink block passes the lengths on both of its routes.
    ``first_keys``: per-batch first key any query row sees under a left window; every page wholly before
    it is NaN-filled too (the pages serving engines recycle behind a sliding window, #3194).
    ``tail_lens``: per-batch length; the unwritten rows past it inside its last live page are NaN-filled.
    """
    B, H, S, D = tensor.shape
    blocks_per_batch = math.ceil(S/block_size)

    padding_seq = (blocks_per_batch * block_size) - S
    if padding_seq > 0:
        zeros = torch.zeros(B,H,padding_seq,D, device=tensor.device, dtype=tensor.dtype)
        cat_tensor = torch.cat((tensor, zeros), axis = 2)
    else:
        cat_tensor = tensor

    reshaped = torch.cat((cat_tensor.clone()).chunk(blocks_per_batch, dim=2), dim=0)
    if layout == "nhd":
        # Token-major pages: the same (pages, H, page, D) logical dims over [pages, page, H, D]
        # physical storage, declared through its real strides (page*H*D, D, H*D, 1).
        reshaped = reshaped.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    elif layout != "hnd":
        raise ValueError(f"paged pool layout must be 'hnd' or 'nhd'; got {layout!r}")
    if seq_lens is not None:
        # Page p of batch b is pool index p*B + b (below): NaN-fill every page past ceil(len / page).
        dead = [p * B + b for b, length in enumerate(seq_lens) for p in range(math.ceil(int(length) / block_size), blocks_per_batch)]
        if dead:
            reshaped[torch.tensor(dead, device=reshaped.device, dtype=torch.int64)] = float("nan")
    if tail_lens is not None:
        for b, length in enumerate(tail_lens):
            length = int(length)
            if length % block_size:
                reshaped[(length // block_size) * B + b, :, length % block_size :] = float("nan")
    if first_keys is not None:
        behind = [p * B + b for b, first in enumerate(first_keys) for p in range(min(int(first) // block_size, blocks_per_batch))]
        if behind:
            reshaped[torch.tensor(behind, device=reshaped.device, dtype=torch.int64)] = float("nan")

    # Page p of batch b lives at pool index p*B + b (the chunk/cat above). The
    # table is stored ROW-MAJOR — each batch's page list contiguous, strides
    # (table_size, table_size, 1, 1) on the (B, 1, table_size, 1) declaration —
    # which is what every framework hands cuDNN (FlashInfer, vLLM, SGLang,
    # Megatron/TE, PyTorch all keep [B, max_pages] int32 row-major).
    table_size = math.ceil(S/block_size)
    page_table = torch.arange(B*table_size, device=tensor.device, dtype=torch.int32).reshape(table_size, B).t().contiguous().reshape(B, 1, table_size, 1)

    return(reshaped, page_table)

def exact_equal(actual, expected, tag, disp_elems):
    both_nan = torch.isnan(actual) & torch.isnan(expected)
    mismatches = torch.where((actual != expected) & ~both_nan)
    mismatch_cnt = mismatches[0].numel()
    num_elements = torch.numel(actual)
    if mismatch_cnt != 0:
        percentage = 100 * mismatch_cnt / num_elements
        if disp_elems > 0:
            print(f"Comparing '{tag}' for exact (bitwise) equality")
            combined = torch.stack(mismatches, dim=-1).tolist()
            count = 0
            for index in combined:
                diff = actual[tuple(index)].float() - expected[tuple(index)].float()
                print(f"idx{index}: {tag}_run1={actual[tuple(index)]}, {tag}_run2={expected[tuple(index)]}, diff={diff:+.2e}")
                count += 1
                if count >= disp_elems:
                    break
            print(f"%%%% Total {mismatch_cnt:,} mismatches ({percentage:.1f}%) when validating '{tag}' for exact equality (first {count} mismatches displayed)")
        else:
            print(f"%%%% Total {mismatch_cnt:,} mismatches ({percentage:.1f}%) when validating '{tag}' for exact equality")
    else:
        print(f"%%%% Exact (bitwise) equality of '{tag}' verified")
    return mismatch_cnt

def approx_equal(alloc, expected, atol, rtol, tag, disp_elems):
    actual, sepbuf, rawbuf = alloc
    mismatches = torch.where(torch.isclose(actual.float(), expected, rtol=rtol, atol=atol, equal_nan=True) == False)
    mismatch_cnt = mismatches[0].numel()
    num_elements = torch.numel(actual)
    if mismatch_cnt != 0:
        percentage = 100 * mismatch_cnt / num_elements
        if disp_elems > 0:
            print(f"Comparing '{tag}' using rtol={rtol:.4e}, atol={atol:.4e}")
            combined = torch.stack(mismatches, dim=-1).tolist()
            count = 0
            for index in combined:
                diff = actual[tuple(index)] - expected[tuple(index)]
                if math.isfinite(diff):
                    print(f"idx{index}: {tag}_gpu={actual[tuple(index)]:+.6e}, {tag}_ref={expected[tuple(index)]:+.6e}, diff={diff:+.2e}")
                else:
                    print(f"idx{index}: {tag}_gpu={actual[tuple(index)]:+.6e}, {tag}_ref={expected[tuple(index)]:+.6e}")
                count += 1
                if count >= disp_elems:
                    break
            print(f"%%%% Total {mismatch_cnt:,} mismatches ({percentage:.1f}%) when validating '{tag}' results (first {count} mismatches displayed)")
        else:
            print(f"%%%% Total {mismatch_cnt:,} mismatches ({percentage:.1f}%) when validating '{tag}' results")

        num_nans       = torch.isnan(actual).sum().item()
        num_infs       = torch.isinf(actual).sum().item()
        num_zeros      = num_elements - torch.count_nonzero(actual)
        num_finites_nz = num_elements - num_nans - num_infs - num_zeros

        print(f"%%%% {tag}_gpu overview: elements={num_elements:,}, finites_nz={num_finites_nz:,}, zeros={num_zeros:,}, nans={num_nans:,}, infs={num_infs:,}")

        num_nans       = torch.isnan(expected).sum().item()
        num_infs       = torch.isinf(expected).sum().item()
        num_zeros      = num_elements - torch.count_nonzero(expected)
        num_finites_nz = num_elements - num_nans - num_infs - num_zeros

        print(f"%%%% {tag}_ref overview: elements={num_elements:,}, finites_nz={num_finites_nz:,}, zeros={num_zeros:,}, nans={num_nans:,}, infs={num_infs:,}")
    else:
        print(f"%%%% Numerical divergence of '{tag}' within limits")

    if sepbuf is not None and not torch.all(torch.isnan(sepbuf)).item():
        print(f"%%%% Buffer '{tag}' overwritten outside its boundaries")
        print(sepbuf)
        mismatch_cnt += 1

    if rawbuf is not None:
        actual.fill_(float('nan'))
        if not torch.all(torch.isnan(rawbuf)).item():
            print(f"%%%% Unused gaps of '{tag}' tensor were overwritten")
            mismatch_cnt += 1

    return mismatch_cnt

def time_execution(fn, *args, num_warmup: int = 3, num_trials: int = 10, num_drop: int = 5, flush_l2: bool = True) -> torch.Tensor:
    l2_flush_buffer = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.int8) if flush_l2 else None
    for _ in range(num_warmup):
        fn(*args)
        torch.cuda.synchronize()
    elapsed_times = torch.zeros(num_trials, dtype=torch.float)
    for i in range(num_trials):
        if l2_flush_buffer is not None:
            l2_flush_buffer.zero_()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        fn(*args)
        end_event.record()
        torch.cuda.synchronize()
        elapsed_times[i] = start_event.elapsed_time(end_event)
        time.sleep(min(elapsed_times[i].item() / 100_000, 1.0))
    del l2_flush_buffer
    return elapsed_times[num_drop:] if num_trials > num_drop else elapsed_times

def time_execution_cupti(fn, *args, num_warmup: int = 3, num_trials: int = 10, num_drop: int = 5, flush_l2: bool = True) -> torch.Tensor:
    l2_flush_buffer = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.int8) if flush_l2 else None
    for _ in range(num_warmup):
        fn(*args)
        torch.cuda.synchronize()
    elapsed_times = torch.zeros(num_trials, dtype=torch.float)
    for i in range(num_trials):
        if l2_flush_buffer is not None:
            l2_flush_buffer.zero_()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
            fn(*args)
            torch.cuda.synchronize()
        matched_kernels = [
            item for item in prof.key_averages()
            if "cudnn" in item.key
            or item.key.startswith("kernel_cutlass")
            or "cutlass3x" in item.key
        ]
        if matched_kernels:
            elapsed_times[i] = sum(item.device_time for item in matched_kernels) / 1000
        time.sleep(min(elapsed_times[i].item() / 100_000, 1.0))
    del l2_flush_buffer
    return elapsed_times[num_drop:] if num_trials > num_drop else elapsed_times

def profile_execution(fn, *args, trace_dir=None):
    activities = [torch.profiler.ProfilerActivity.CUDA]
    if trace_dir:
        activities.append(torch.profiler.ProfilerActivity.CPU)
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
        on_trace_ready=(torch.profiler.tensorboard_trace_handler(trace_dir) if trace_dir else None),
    ) as prof:
        fn(*args)
        torch.cuda.synchronize()
    print("Sorted by CUDA time:")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
    print()
    if torch.profiler.ProfilerActivity.CPU in activities:
        print("Sorted by CPU time:")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
        print()

def print_section_begin(msg, width=80):
    print(f" {msg} ".center(width, "="))

def print_section_end(width=80):
    print("=" * width)
