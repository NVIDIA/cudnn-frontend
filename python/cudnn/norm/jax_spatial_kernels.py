# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""XLA buffer adapters for the native spatial and adaptive normalization kernels."""

import cutlass
import cutlass.cute as cute

from .config_sm100 import TemplateParams, choose_block_threads, make_cfg


def make_rowwise(spec, dtype, has_beta, epsilon, *, backward=False, affine=None):
    from . import affine_kernels
    from .fprop.kernels import groupnorm_sm100 as fwd
    from .bprop.kernels import groupnorm_sm100 as bwd

    cfg = make_cfg(TemplateParams(spec.variant, dtype, has_beta), spec.M, staged_rows=2 if backward else 1)
    constants = (spec.M, cfg.V, cfg.block_threads, cfg.elem_bytes, cfg.stage_mode, cfg.vec, has_beta)

    @cute.jit
    def forward(stream, x, gamma, beta, y, mean, rstd):
        x = cute.make_tensor(x.iterator, cute.make_layout((spec.R, spec.M), stride=(spec.M, 1)))
        gamma = cute.make_tensor(gamma.iterator, cute.make_layout(spec.gamma_len))
        if cutlass.const_expr(has_beta):
            beta = cute.make_tensor(beta.iterator, cute.make_layout(spec.gamma_len))
        if cutlass.const_expr(affine is not None):
            affine_kernels.forward(
                x,
                gamma,
                beta,
                y,
                mean,
                rstd,
                cutlass.Float32(epsilon),
                spec.R,
                spec.M,
                cfg.V,
                cfg.block_threads,
                cfg.elem_bytes,
                cfg.stage_mode,
                cfg.vec,
                spec.has_mean,
                has_beta,
                affine,
                stream,
            )
        else:
            fwd._gn_fwd_host(
                x,
                y,
                gamma,
                beta,
                mean,
                rstd,
                cutlass.Int32(spec.R),
                cutlass.Int32(spec.groups_per_sample),
                cutlass.Int32(spec.channels_per_group),
                cutlass.Int32(spec.gamma_inner_span),
                cutlass.Float32(epsilon),
                *constants,
                stream,
            )

    @cute.jit
    def backward_launch(stream, dy, x, gamma, mean, rstd, dx, dgamma, dbeta, dgamma_partials=None, dbeta_partials=None):
        x = cute.make_tensor(x.iterator, cute.make_layout((spec.R, spec.M), stride=(spec.M, 1)))
        dy = cute.make_tensor(dy.iterator, cute.make_layout((spec.R, spec.M), stride=(spec.M, 1)))
        gamma = cute.make_tensor(gamma.iterator, cute.make_layout(spec.gamma_len))
        if cutlass.const_expr(affine is not None):
            affine_kernels.backward(
                dy,
                x,
                gamma,
                mean,
                rstd,
                dx,
                dgamma,
                dbeta,
                spec.R,
                spec.M,
                cfg.V,
                cfg.block_threads,
                cfg.elem_bytes,
                cfg.stage_mode,
                cfg.vec,
                spec.has_mean,
                has_beta,
                affine,
                stream,
            )
        else:
            bwd._gn_bwd_host(
                dy,
                x,
                gamma,
                mean,
                rstd,
                dx,
                dgamma,
                dbeta,
                cutlass.Int32(spec.R),
                cutlass.Int32(spec.groups_per_sample),
                cutlass.Int32(spec.channels_per_group),
                cutlass.Int32(spec.gamma_inner_span),
                *constants,
                stream,
            )

    return backward_launch if backward else forward


def make_spatial_backward(spec, dtype, has_beta, epsilon, affine, sm_count):
    from .bprop.kernels import groupnorm_fast_sm100 as fast
    from .dtypes import DTYPE_BYTES, DTYPE_TO_CUTLASS

    eb = DTYPE_BYTES[dtype]
    if affine is not None or not fast.eligible(spec, eb):
        return make_rowwise(spec, dtype, has_beta, epsilon, backward=True, affine=affine), None
    cpg, gps = spec.channels_per_group, spec.groups_per_sample
    ctas = max(gps, min(4 * sm_count, spec.R) // gps * gps)
    threads = fast.block_threads(spec, eb)
    shared = 2 * spec.M * eb + 2 * threads * 4 + fast.red_scratch_len(threads) * 4 + 256
    constants = (
        spec.M,
        fast._vec_for(spec.gamma_inner_span, eb),
        cpg,
        spec.gamma_inner_span,
        gps,
        threads,
        cutlass.Int16 if eb == 2 else cutlass.Int32,
        DTYPE_TO_CUTLASS[dtype],
        spec.has_mean,
        has_beta,
        shared,
        (spec.gamma_len + 127) // 128,
        128,
    )

    @cute.jit
    def launch(stream, dy, x, gamma, mean, rstd, dx, dgamma, dbeta, dgamma_partials, dbeta_partials):
        layout = cute.make_layout(spec.R * spec.M)
        x = cute.make_tensor(x.iterator, layout)
        dy = cute.make_tensor(dy.iterator, layout)
        dx = cute.make_tensor(dx.iterator, layout)
        gamma = cute.make_tensor(gamma.iterator, cute.make_layout(spec.gamma_len))
        fast._gn_bwd_fast_host(
            dy,
            x,
            dx,
            gamma,
            mean,
            rstd,
            dgamma_partials,
            dbeta_partials,
            dgamma,
            dbeta,
            cutlass.Int32(spec.R),
            cutlass.Int32(ctas),
            *constants,
            stream,
        )

    return launch, (ctas * cpg,)


def make_batchnorm(spec, has_beta, epsilon, momentum, training, update_running, *, backward=False):
    from .fprop.kernels import batchnorm_sm100 as fwd
    from .bprop.kernels import batchnorm_sm100 as bwd

    threads = choose_block_threads(spec.count)

    @cute.jit
    def forward(stream, x, gamma, beta, running_mean, running_var, y, mean, rstd):
        x = cute.make_tensor(x.iterator, cute.make_layout((spec.N, spec.C, spec.S), stride=(spec.C * spec.S, spec.S, 1)))
        fwd._bn_fwd_host(
            x,
            y,
            gamma,
            beta,
            mean,
            rstd,
            running_mean,
            running_var,
            cutlass.Int32(spec.C),
            cutlass.Int32(spec.N),
            cutlass.Int32(spec.S),
            cutlass.Float32(epsilon),
            cutlass.Float32(momentum),
            threads,
            has_beta,
            training,
            update_running,
            stream,
        )

    @cute.jit
    def backward_launch(stream, dy, x, gamma, mean, rstd, dx, dgamma, dbeta):
        layout = cute.make_layout((spec.N, spec.C, spec.S), stride=(spec.C * spec.S, spec.S, 1))
        x = cute.make_tensor(x.iterator, layout)
        dy = cute.make_tensor(dy.iterator, layout)
        bwd._bn_bwd_host(
            dy,
            x,
            gamma,
            mean,
            rstd,
            dx,
            dgamma,
            dbeta,
            cutlass.Int32(spec.C),
            cutlass.Int32(spec.N),
            cutlass.Int32(spec.S),
            threads,
            has_beta,
            stream,
            training,
        )

    return backward_launch if backward else forward


def make_batch_invariant(spec, dtype, epsilon, device):
    from .batch_invariant._schedule import select_schedule
    from .batch_invariant.kernel import _launch, make_config

    schedule = select_schedule(spec.R, spec.M, dtype, device)
    cfg = make_config(schedule.cls, schedule.knobs, dtype, dtype, True)

    @cute.jit
    def launch(stream, x, gamma, beta, y, mean, rstd):
        _launch(
            cfg,
            x.iterator.toint(),
            gamma.iterator.toint(),
            y.iterator.toint(),
            rstd.iterator.toint(),
            cutlass.Int32(spec.R),
            cutlass.Int64(spec.M),
            cutlass.Int64(spec.M),
            cutlass.Float32(epsilon),
            cutlass.Int32(schedule.grid),
            stream,
        )

    return launch
