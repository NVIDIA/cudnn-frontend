# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure operand admission rules shared by graph lowering and kernel selection.

These checks inspect declared dtype/layout metadata only; they do not select
an architecture, import a compiler, or prepare an execution plan.
"""


def per_k_scale_reject(*, op, operand_dtype, load_dtype, major, scale_stride, scale_dtype, compute_dtype, out_dtype) -> str | None:
    """Shared eligibility for the legacy unit-stride per-K loading ABI.

    Graph preparation uses this before choosing the optimization; the registry
    also checks it for callers supplying FusionChain directly.
    """
    checks = (
        (op != "mul", "only mul is implemented"),
        (operand_dtype not in ("bf16", "fp16"), "operand must be BF16 or FP16"),
        (load_dtype is not None, "operand load casts are not implemented"),
        (major != "k", "operand must be K-major"),
        (scale_stride != 1, "scale K axis must have unit stride"),
        (scale_dtype not in ("bf16", "fp16", "fp32"), "scale must be BF16, FP16 or FP32"),
        (compute_dtype != "fp32", "multiply must compute in FP32"),
        (out_dtype != operand_dtype, "multiply result must match the MMA operand dtype"),
    )
    return next((reason for rejected, reason in checks if rejected), None)


def linear_token_sf_reject(dim, stride, rows, scale_k) -> str | None:
    """GATHER SF layout support, shared by graph checks and runtime binding."""
    if dim is None or stride is None or tuple(dim) != (1, rows, scale_k):
        return f"MoE GATHER token SF must have shape [1, {rows}, {scale_k}]"
    if len(stride) != 3 or stride[2] != 1 or stride[1] < ((scale_k + 15) // 16) * 16 or stride[1] % 16:
        return "MoE GATHER token SF needs contiguous K scales and a row stride padded to a multiple of 16 bytes"
    return None


def template_stride_contract(chain, *, family=None, vec_bytes_epi=None) -> tuple[int, int] | None:
    """Return the operand-stride divisibility contract of the selected kernel template.

    The plain and grouped-gather templates declare every non-unit operand stride
    as a 16-byte multiple in ``problem_size`` (``_sym_operand_strides``).  Their
    B fake tensor additionally derives its N, K and L strides from ``sym_n``,
    whose divisibility is the epilogue vector width in elements.  The two
    contracts are independent and both are enforced by the TVM FFI at launch;
    checking them here lets planning reject a layout before it is offered.
    """
    from .dtypes import DTYPE_BYTES, MAX_EPI_CHUNK_ELEMS, _compute_output_vec_bytes, _pow2_floor

    if chain.has_block_scale or chain.has_mainloop_fusion:
        return None
    out_bytes = DTYPE_BYTES[chain.output_dtype]
    ab_stride_elems = 16 // DTYPE_BYTES[chain.matmul.a_dtype]
    if vec_bytes_epi is not None:
        out_vec_elems = max(1, int(vec_bytes_epi) // out_bytes)
    else:
        if family is None:
            from . import arch_family

            family = arch_family.active_family()
        fam = family
        if fam == "sm120":
            row_per_lane = bool(chain.quants) and (chain.has_moe or not chain.has_block_scale)
            cap = 32 if row_per_lane else 8
            if not chain.quants:
                cap = min(cap, _pow2_floor(chain.matmul.N, cap=MAX_EPI_CHUNK_ELEMS))
        else:
            cap = MAX_EPI_CHUNK_ELEMS
        vec = _compute_output_vec_bytes(chain)
        out_vec_elems = max(1, min(vec, cap * out_bytes) // out_bytes)
    return ab_stride_elems, out_vec_elems


def kernel_operand_stride_reject(role, *, is_b, major, strides, ab_stride_elems, out_vec_elems) -> str | None:
    """Check one operand's kernel-order ``(M|N, K, L)`` strides.

    ``major`` is the chain's A major (``k``/``m``) or B major (``k``/``n``).
    """
    unit = 1 if major == "k" else 0
    names = ("N" if is_b else "M", "K", "L")
    bad = []
    if int(strides[unit]) != 1:
        bad.append(f"{role}: {major}-major requires a unit {names[unit]} stride, got strides={tuple(strides)}")
    for mode, value in enumerate(strides):
        if mode == unit:
            continue
        need = ab_stride_elems
        if is_b and (mode == 2 or (mode == 1 and major == "n")):
            need = max(need, out_vec_elems)
        if int(value) % need:
            bad.append(f"{role} {names[mode]} stride {int(value)} must be a multiple of {need} elements")
    return "; ".join(bad) or None
