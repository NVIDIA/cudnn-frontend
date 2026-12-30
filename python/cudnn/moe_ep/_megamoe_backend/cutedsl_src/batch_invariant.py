# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Construct a batch-invariant MegaMoE while retaining the selected kernel's launch ABI."""

import cutlass
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import CuTeDSL

from .api import ImplDesc, KernelClass, KernelFactory, ProblemDesc
from .helpers.bi_arithmetic.input_quantization import BatchInvariantInputQuantization
from .helpers.block_scaled_batch_invariant import canonical_tile
from .quant_def import CombineFormat, QuantKind


_MXFP8 = ("mxfp8_e4m3", "mxfp8_e5m2")
_W8A16 = {"bf16_mxfp8_e4m3": cutlass.Float8E4M3FN, "bf16_mxfp8_e5m2": cutlass.Float8E5M2}
_BLOCK_SCALED = ("nvfp4", "mxfp4", "mxfp4_mxfp8")


def _validate_implementation(kind, variant):
    if not (
        variant == "standard"
        or (variant == "genphase" and kind in (*_BLOCK_SCALED, *_MXFP8))
        or (variant == "legacy" and kind in _MXFP8)
    ):
        raise ValueError(f"Unsupported batch_invariant implementation {variant!r} for {kind}.")


def _bind(fields, name, value):
    """Reject conflicting native and common spellings of a descriptor field."""
    if name in fields and fields[name] != value:
        raise ValueError(f"Conflicting {name} values: {fields[name]!r} and {value!r}.")
    fields[name] = value


def _mxfp8_forward(problem, impl, rubin, is_inference, variant):
    """Translate common descriptor names to the training forward schedule."""
    if rubin:
        from .kernel_src.rubin.training.mega.fwd_glu.glu_mxfp8_mega_moe_kernel import (
            Sm107MegaMoEMxfp8GluKernel as kernel,
        )
    else:
        from .kernel_src.blackwell.training.mega.fwd_glu.glu_mxfp8_mega_moe_kernel import (
            Sm100MegaMoEMxfp8GluKernel as kernel,
        )

    if "legacy_activation" in problem:
        raise ValueError("Select the MXFP8 arithmetic with ImplDesc.implementation.")
    if variant == "legacy":
        if rubin or not problem["apply_topk_at_fc1"] or problem["combine_format"].name == "16e2m1xbf16":
            raise ValueError("Legacy MXFP8 requires Blackwell, early routing and BF16 or MXFP8 combine.")
        problem["legacy_activation"] = True
    if variant == "genphase":
        # Retain the same arithmetic in the training kernel for short and long prompts.
        if problem["combine_format"].is_quantized or impl.get("skip_topk_reduce") or impl.get("topk_reduce_persistent"):
            raise ValueError("MXFP8 GenPhase requires finalized BF16 combine.")
    if problem.pop("topk_index_dtype", cutlass.Int32) is not cutlass.Int32:
        raise ValueError("MXFP8 training forward consumes Int32 topk indices.")
    problem.setdefault("local_rank", 0)
    if problem.get("data_token_capacity") is None:
        problem.setdefault(
            "max_recv_size_per_rank", problem["world_size"] * problem["max_tokens_per_rank"] * problem["topk"]
        )
    if impl.get("fc2_tma_stages") is None:
        impl.pop("fc2_tma_stages", None)
    if impl.get("fallback_cluster_shape_mn") is None:
        impl.pop("fallback_cluster_shape_mn", None)
    if "cluster_shape_mn" in impl:
        _bind(impl, "cluster_shape_mnk", (*impl.pop("cluster_shape_mn"), 1))
    if "schedule_policy" in impl:
        mode, hint = impl.pop("schedule_policy")
        _bind(impl, "schedule_mode", mode)
        if hint is not None:
            _bind(impl, "group_hint", hint)
    if "work_id_mode" in impl:
        mode = impl.pop("work_id_mode")
        _bind(impl, "load_balance_mode", "static" if mode == "grid_stride" else mode)
    for src, dst in (
        ("reduce_topk_in_kernel", "fc2_in_kernel_topk_reduce"),
        ("epi_flag_batches", "epi_flag_batch"),
        ("token_in_flag_batch", "flag_batch"),
    ):
        if src in impl:
            _bind(impl, dst, impl.pop(src))
    options = dict(
        mma_tiler_mnk=(256, 256, 128),
        cluster_shape_mnk=(2, 1, 1),
        use_2cta_instrs=True,
        group_hint=impl["launch_cluster_count"],
        token_padding_block=128,
        sf_padding_block=128,
        load_balance_mode="static",
        force_static_sched=True,
        clc_bundle_size=None,
        num_sched_stages=None,
        acc_dtype=cutlass.Float32,
        sf_vec_size=32,
        drop_on_overflow=True,
        fc2_in_kernel_topk_reduce=False,
        token_back_mode="epi_warps",
        epi_flag_batch=(1, 1),
        flag_batch=1,
        generate_c=True,
        use_stg_fc1=False,
        act_func="swiglu",
        fc2_use_bulk=False,
        **({"schedule_mode": "grouped"} if rubin else {}),
    )
    options.update(impl)
    if is_inference:
        options.update(generate_c=False, enable_col_quant=False)
        if "use_stg_fc1_c" in options:
            options["use_stg_fc1_c"] = False
    extra = (problem.keys() - kernel.problem_desc_require().keys()) | (
        options.keys() - kernel.impl_desc_require().keys()
    )
    if extra:
        raise ValueError(f"Unsupported MXFP8 forward fields: {sorted(extra)}")
    return kernel(ProblemDesc(problem), ImplDesc(options))


def _tiled_forward(problem, impl, rubin, genphase, is_inference):
    kind = problem["quant_kind"]
    problem.setdefault("a_major_mode", OperandMajorMode.K)
    problem.setdefault("b_major_mode", OperandMajorMode.K)
    problem.setdefault("topk_index_dtype", cutlass.Int64)
    decode = rubin and genphase
    options = dict(
        cluster_shape_mn=(4, 1) if genphase else (2, 1),
        use_2cta_instrs=True,
        schedule_policy=("decode" if decode else "grouped", None),
        work_id_mode="atomic_counter" if decode else "grid_stride",
        token_padding_block=128,
        sf_padding_block=128,
        token_in_flag_batch=1,
        token_back_mode="epi_warps",
        fc2_use_bulk=genphase,
        reduce_topk_in_kernel=False,
    )
    if kind == "bf16":
        from .kernel_src.blackwell.training.mega.forward_swapab.swap_ab_mega_moe_bf16_kernel import (
            SwapAbMegaMoeBf16Kernel,
            SwapAbMegaMoeBf16PtwKernel,
        )

        tile = impl.get("mma_tiler_mnk", (256, 128, 64))
        if type(tile) is not tuple or len(tile) != 3:
            raise ValueError("BF16 mma_tiler_mnk must be an (M, N, K) tuple.")
        options.update(
            mma_tiler_mnk=tile,
            cluster_shape_mn=(2 if tile[0] == 256 else 1, 1),
            use_2cta_instrs=tile[0] == 256,
            epi_flag_batches=(1, 1),
            generate_c=True,
            external_dispatch_pool=True,
        )
        kernel = SwapAbMegaMoeBf16PtwKernel if "act_func" in impl else SwapAbMegaMoeBf16Kernel
        return kernel(ProblemDesc(problem), ImplDesc(options | impl), is_inference=is_inference)
    options.update(mma_tiler_mnk=canonical_tile(kind, rubin=rubin, genphase=genphase), epi_flag_batches=(4, 2))
    if rubin or genphase:
        mode = "2x" if rubin else "1x"
        options.update(mma_k_mode=mode, mma_instruction_mnk=(256, 128, QuantKind(kind).instruction_k(mode)))
    if rubin and genphase:
        from .kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel_gen_specialized import (
            BlockScaledSwapAbGenphaseMoeKernel as kernel,
        )
    elif rubin:
        from .kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (
            BlockScaledSwapAbMegaMoeKernel as kernel,
        )
    elif genphase:
        from .kernel_src.blackwell.inference.genphase.block_scaled_swap_ab_mega_moe_kernel_gen_specialized import (
            BlockScaledSwapAbGenphaseMoeKernel as kernel,
        )
    else:
        from .kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (
            BlockScaledSwapAbMegaMoeKernel as kernel,
        )

    # GenPhase fixes the operand layout and passes the activation recipe
    # straight through to the epilogue, outside its own required fields.
    if problem["a_major_mode"] != OperandMajorMode.K or problem["b_major_mode"] != OperandMajorMode.K:
        raise ValueError("Batch-invariant inference requires K-major operands.")
    epilogue_fields = {
        "a_major_mode",
        "b_major_mode",
        "gate_activation",
        "swiglu_alpha",
        "swiglu_beta",
        "situ_beta",
        "situ_linear_beta",
    }
    extra = (problem.keys() - kernel.problem_desc_require().keys() - epilogue_fields) | (
        impl.keys() - kernel.impl_desc_require().keys() - options.keys()
    )
    if extra:
        raise ValueError(f"Unsupported {kind} fields: {sorted(extra)}")
    return kernel(ProblemDesc(problem), ImplDesc(options | impl))


class BatchInvariantMegaMoE(KernelFactory):
    """Select the native kernel by operand format and target, independently of token count.

    The result is the concrete KernelClass, so sizing, AOT compilation and launches
    use its native ABI. Both roles share training forward for BF16 and MXFP8.
    BF16 selects the single-projection kernel for ImplDesc.act_func of
    "identity", "srelu" or "tanh_clamp_srelu_act". Its intermediate_gateup_size
    is the full FC2 K dimension and output_dtype selects the final row dtype.
    For other formats only inference is available. Requesting training explicitly
    for those formats fails before allocating any workspace.
    """

    @staticmethod
    def input_quantization(
        problem_desc: ProblemDesc, impl_desc: ImplDesc | None = None
    ) -> BatchInvariantInputQuantization:
        """Build the optional BF16 input staging kernel for a block-scaled forward."""
        if problem_desc.get("batch_invariant") is not True:
            raise ValueError("Set batch_invariant=True on ProblemDesc.")
        width = problem_desc["hidden_size"]
        if problem_desc.get("activation_hidden_size", width) != width:
            raise ValueError("batch_invariant requires full-width input rows.")
        kind = problem_desc["quant_kind"]
        if impl_desc is not None:
            _validate_implementation(kind, impl_desc.get("implementation", "standard"))
        return BatchInvariantInputQuantization(kind, width)

    def __new__(cls, problem_desc: ProblemDesc, impl_desc: ImplDesc, *, is_inference: bool = True) -> KernelClass:
        if problem_desc.get("batch_invariant") is not True or "batch_invariant" in impl_desc:
            raise ValueError("Set batch_invariant=True on ProblemDesc.")
        if type(is_inference) is not bool:
            raise TypeError("is_inference must be a bool.")
        target = CuTeDSL._get_dsl().get_arch_enum()
        if target.major != 10 or target.minor not in (0, 3, 7):
            raise ValueError("Batch-invariant MegaMoE requires SM100, SM103 or SM107.")
        rubin = target.minor == 7
        problem, impl = dict(problem_desc), dict(impl_desc)
        kind = problem.get("quant_kind")
        if kind not in ("bf16", *_MXFP8, *_BLOCK_SCALED, "bf16_nvfp4", *_W8A16):
            raise ValueError(f"Unsupported batch_invariant quant_kind={kind!r}.")
        if kind != "bf16" and "output_dtype" in problem:
            raise ValueError("batch_invariant ProblemDesc.output_dtype requires quant_kind='bf16'.")
        if kind != "bf16" and impl.get("act_func") in ("identity", "srelu", "tanh_clamp_srelu_act"):
            raise ValueError("A pointwise batch_invariant ImplDesc.act_func requires quant_kind='bf16'.")
        for field in ("act_func", "tanh_clamp_scale"):
            if field in problem:
                raise ValueError(f"Set {field} on ImplDesc for the BF16 PTW kernel.")
        for field in (
            "expert_count",
            "intermediate_gateup_size",
            "hidden_size",
            "topk",
            "world_size",
            "max_tokens_per_rank",
        ):
            if type(problem.get(field)) is not int or problem[field] <= 0:
                raise ValueError(f"batch_invariant requires positive integer {field}.")
        if problem["expert_count"] % problem["world_size"] or problem["topk"] > min(problem["expert_count"], 32):
            raise ValueError("batch_invariant requires equal expert shards and topk <= min(32, expert_count).")
        if type(impl.get("launch_cluster_count")) is not int or impl["launch_cluster_count"] <= 0:
            raise ValueError("Set launch_cluster_count to a positive resident cluster count.")
        variant = impl.pop("implementation", "standard")
        _validate_implementation(kind, variant)
        if kind not in ("bf16", *_MXFP8) and (
            not is_inference
            or any(impl.get(key) for key in ("generate_c", "external_dispatch_pool", "enable_col_quant"))
        ):
            raise ValueError(f"{kind} only has an inference kernel and cannot emit training outputs.")
        if kind not in ("bf16", *_MXFP8):
            for key in ("generate_c", "external_dispatch_pool", "enable_col_quant"):
                impl.pop(key, None)
        problem.setdefault("gate_up_clamp", None)
        # W4A16 historically applies routing weights after the BF16 handoff.
        problem.setdefault("apply_topk_at_fc1", kind != "bf16_nvfp4")
        problem.setdefault("combine_format", CombineFormat.parse("bf16"))
        if not isinstance(problem["combine_format"], CombineFormat) or problem["combine_format"].name not in (
            "bf16",
            "16e2m1xbf16",
            "32e4m3xe8m0",
        ):
            raise ValueError("batch_invariant requires BF16, NVFP4 or MXFP8 E4M3 combine.")
        if kind in _MXFP8:
            return _mxfp8_forward(problem, impl, rubin, is_inference, variant)
        if kind == "bf16" or kind in _BLOCK_SCALED:
            return _tiled_forward(problem, impl, rubin, variant == "genphase", is_inference)
        problem.pop("quant_kind")
        if "skip_topk_reduce" in impl:
            _bind(problem, "skip_topk_reduce", impl.pop("skip_topk_reduce"))
        if kind == "bf16_nvfp4":
            from .kernel_src.blackwell.inference.w4a16.forward import BlackwellInferenceW4A16MegaMoE

            return BlackwellInferenceW4A16MegaMoE(ProblemDesc(problem), ImplDesc(impl))
        from .kernel_src.blackwell.inference.w8a16.forward import W8A16MegaMoE

        _bind(problem, "weight_dtype", _W8A16[kind])
        return W8A16MegaMoE(ProblemDesc(problem), ImplDesc(impl))
