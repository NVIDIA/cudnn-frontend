# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``DualWgradRole``: dW1 and dW2 in one warp-specialized loop, on the Rubin wgrad kernel's per-tile code.

    dW1 = col_quant(x)^T @ fc1_col_output -> (E, H, G)
    dW2 = fc1_recompute^T @ grad_y2       -> (E, I, H)

The GEMMs have different operand majors, so each is a full ``BlockScaledMoeWgradKernel`` configuration (``dw1`` /
``dw2``, built from the two supplied problems); the warps call the ``tma_tile`` / ``mma_tile`` / ``store_tile`` of the GEMM
a tile belongs to. ``check_shared_config`` checks on the host that both share the SMEM layout, pipelines and TMEM. Tiles are
claimed from a GMEM ticket counter over [dW1][dW2] (``DualWgradScheduler``) by the cluster leaders: a 2x2 cluster runs a
ticket's four CTA tiles at once; a 2x1 (fallback) cluster runs its two N halves one after the other, so any mix of
cluster shapes completes every ticket.
"""
from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Int32, extract_mlir_values, new_from_mlir_values
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from ......api import ImplDesc, ProblemDesc
from ......helpers.device_workspace import DeviceWorkspace
from ......quant_def import QuantKind
from .....schedulers.wgrad_mapping import WgradWorkTileInfo, make_wgrad_done_tile, make_wgrad_work_tile
from .....schedulers.wgrad_scheduler import BlackwellMoeWgradScheduler
from .....schedulers.work_id_claim import AtomicCounterWorkIdState, WorkIdExhaustedSentinel, claim_work_id
from ...traditional.wgrad.block_scaled_moe_wgrad_kernel import BlockScaledMoeWgradKernel

def positive_int(field, value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{field} must be a static positive integer, got {value!r}")


def default_wgrad_problems(*, experts, hidden, intermediate, quant_kind, pool_padding):
    """Original structured caller contract, with K-major col_quant(x)."""
    kind = QuantKind(quant_kind)

    def problem(m: int, n: int, a_major: OperandMajorMode, b_major: OperandMajorMode) -> ProblemDesc:
        return ProblemDesc({
            "expert_count": experts, "intermediate": n, "hidden": m,
            "a_dtype": kind.activation_dtype, "b_dtype": kind.activation_dtype, "sf_dtype": kind.sf_dtype,
            "output_dtype": cutlass.BFloat16, "acc_dtype": cutlass.Float32, "ab_quant_kind": kind.value,
            "a_major_mode": a_major, "b_major_mode": b_major, "output_layout": utils.LayoutEnum.ROW_MAJOR,
            "input_order": "tensor2d", "output_storage_mode": "dense", "global_scale_mode": "none",
            "accumulate_on_output": False, "fix_pad_size": pool_padding,
        })

    k, mn = OperandMajorMode.K, OperandMajorMode.MN
    return problem(hidden, 2 * intermediate, k, mn), problem(intermediate, hidden, mn, k)


def wgrad_descriptors(*, experts, hidden, intermediate, quant_kind, pool_padding, cluster_shape_mn=None):
    """Compatibility factory for callers requesting the original fixed K-major recipe."""
    dw1, dw2 = default_wgrad_problems(experts=experts, hidden=hidden, intermediate=intermediate,
                                      quant_kind=quant_kind, pool_padding=pool_padding)
    validate_wgrad_problems(dw1, dw2, DualWgradRole.mma_tiler_mnk[2])
    impl = DualWgradRole.make_wgrad_impl_desc(cluster_shape_mn or DualWgradRole.cluster_shape_mn)
    return (dw1, impl), (dw2, impl)


def validate_wgrad_problems(dw1, dw2, k_tile):
    """Check both pools before allocating scheduler tickets for either GEMM."""
    requirements = BlockScaledMoeWgradKernel.problem_desc_require()
    for name, desc in (("dw1_problem", dw1), ("dw2_problem", dw2)):
        if not isinstance(desc, ProblemDesc):
            raise TypeError(f"{name} must be a ProblemDesc")
        desc.validate(requirements, component_name=name)
        for key in desc:
            if key not in requirements:
                raise ValueError(f"Unknown field {name}.{key}")
        for key in ("expert_count", "hidden", "intermediate", "fix_pad_size"):
            positive_int(f"{name}.{key}", desc.get(key))
        if desc["fix_pad_size"] % k_tile:
            raise ValueError(f"{name}.fix_pad_size must be a multiple of {k_tile}")

    for key, expected in (("expert_count", dw1["expert_count"]), ("fix_pad_size", dw1["fix_pad_size"]),
                          ("intermediate", dw1["hidden"]), ("ab_quant_kind", dw1["ab_quant_kind"])):
        if dw2[key] != expected:
            raise ValueError(f"dw2_problem.{key} must be {expected!r}, got {dw2[key]!r}")
    if dw1["intermediate"] != 2 * dw2["hidden"]:
        raise ValueError(f"dw1_problem.intermediate must be {2 * dw2['hidden']}, got {dw1['intermediate']}")

    kind = QuantKind(dw1["ab_quant_kind"])
    if kind.weight_dtype is not kind.activation_dtype:
        raise NotImplementedError(f"Mixed WGrad operand formats ({kind.value}) are not supported")
    k, mn = OperandMajorMode.K, OperandMajorMode.MN
    for name, desc, a_modes, b_mode in (("dw1_problem", dw1, (k, mn), mn), ("dw2_problem", dw2, (mn,), k)):
        if desc["a_major_mode"] not in a_modes:
            raise NotImplementedError(f"{name}.a_major_mode must be one of {a_modes}")
        for key, expected in (
            ("b_major_mode", b_mode), ("a_dtype", kind.activation_dtype), ("b_dtype", kind.weight_dtype),
            ("sf_dtype", kind.sf_dtype), ("output_dtype", cutlass.BFloat16), ("acc_dtype", cutlass.Float32),
            ("output_layout", utils.LayoutEnum.ROW_MAJOR), ("input_order", "tensor2d"),
            ("output_storage_mode", "dense"), ("global_scale_mode", "none"), ("accumulate_on_output", False),
        ):
            if desc[key] != expected:
                raise NotImplementedError(f"{name}.{key} must be {expected!r}, got {desc[key]!r}")


class DualWgradScheduler(BlackwellMoeWgradScheduler):
    """Ticket space of two wgrad GEMMs, claimed through a GMEM atomic counter by 2x2 and 2x1 clusters.

    A ticket is one 2x2 cluster tile. A 2x1 cluster claims whole tickets too and runs the two N halves in turn
    (``second_half``). Its tickets take twice as long, so once a 2x2 cluster has started (``started_region``) a 2x1
    cluster stops claiming with one ticket per started 2x2 cluster left: a started 2x2 cluster claims until none are
    left, so every ticket still runs. With no 2x2 cluster at all the 2x1 clusters claim them all."""

    claim_counter_region = "combine_wgrad.wgrad_ticket_counter"
    started_region = "combine_wgrad.wgrad_clusters_started"
    fallback_mode_region = "combine_wgrad.fallback_mode"   # 0 undecided, then FALLBACK_SKIPS / FALLBACK_JOINS
    FALLBACK_SKIPS, FALLBACK_JOINS = 1, 2

    def __init__(self, first, second, *, slots: int) -> None:
        """``first`` / ``second``: the dW1 / dW2 ``BlockScaledMoeWgradKernel`` configurations (the scheduler takes the
        first's cluster / tile / raster, as its own scheduler does); ``slots`` = persistent grid depth (clusters)."""
        super().__init__(
            ProblemDesc({"expert_count": first.expert_count, "hidden": first.hidden,
                         "intermediate": first.intermediate, "a_dtype": first.a_dtype, "b_dtype": first.b_dtype}),
            # the base as a fixed-cluster scheduler: the ticket claim below serves both cluster shapes
            ImplDesc({"mma_tiler_mnk": first.mma_tiler_mnk, "cluster_shape_mn": first.cluster_shape_mn,
                      "use_2cta_instrs": first.use_2cta_instrs,
                      "raster_order": first.scheduler.raster_order,
                      "num_scheduler_consumer_threads": first.scheduler_consumer_thread_count}),
        )
        if self.raster_order != "along_m":
            raise ValueError(f"wgrad role: raster_order {self.raster_order!r} is not supported (ticket order)")
        self.e1 = first.expert_count
        self.ctm1, self.ctn1 = self.cluster_tiles(first.hidden, first.intermediate)
        self.ctm2, self.ctn2 = self.cluster_tiles(second.hidden, second.intermediate)
        self.t1 = self.e1 * self.ctm1 * self.ctn1
        self.ticket_count = self.t1 + second.expert_count * self.ctm2 * self.ctn2
        self.slots = int(slots)
        self.offs2 = None

    def cluster_tiles(self, hidden: int, intermediate: int):
        """Cluster tiles along M and N of one GEMM."""
        cta_m, cta_n, _ = self.cta_tile_shape_mnk
        cm, cn = self.cluster_shape_mn
        return -(-hidden // (cta_m * cm)), -(-intermediate // (cta_n * cn))

    def register_device_workspace(self, device_workspace) -> None:
        device_workspace.register(self.claim_counter_region, cutlass.Int32, (1,), buffer_space="local",
                                  reset="tail_reset")
        device_workspace.register(self.started_region, cutlass.Int32, (1,), buffer_space="local", reset="tail_reset")
        device_workspace.register(self.fallback_mode_region, cutlass.Int32, (1,), buffer_space="local",
                                  reset="tail_reset")

    def get_grid_shape(self, *, max_active_clusters=None, problem_desc=None):
        cm, cn = self.cluster_shape_mn
        return cm, cn, self.slots

    @cute.jit
    def assign_device_members(self, *, offs, is_fallback_cluster: cutlass.Constexpr[bool], smem_workspace, smem_base,
                              device_workspace) -> None:
        """Work transport + an atomic-counter claim channel on the CLC SMEM slots (CLC itself is not usable: a 2x1
        cluster pushes before it claims, and claims whole tickets)."""
        self.create_scheduler_pipelines(smem_workspace, smem_base)
        self.offs = offs
        self.current_work = make_wgrad_done_tile()
        cm, cn = self.cluster_shape_mn
        cluster_size = cm if is_fallback_cluster else cm * cn
        cluster_pipeline = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * cluster_size),
            barrier_storage=smem_workspace.ptr(self.clc_mbarriers_region, smem_base),
            defer_sync=True,
        )
        self._work_id_state = AtomicCounterWorkIdState(
            counter_pointer=device_workspace.ptr(self.claim_counter_region),
            counter_count=1,
            broadcast_pointer=smem_workspace.ptr(self.clc_response_region, smem_base),
            is_leader_cta=cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) == Int32(0),
            cluster_pipeline=cluster_pipeline,
            producer_state=pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1),
            consumer_state=pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1),
            cluster_size=cluster_size,
            max_work_id=Int32(WorkIdExhaustedSentinel),   # no cutoff (see ``set_cutoff``)
        )

    @cute.jit
    def gemm_tile(self, local, ctm: int, ctn: int, offs, sub_m, sub_n):
        """Ticket ``local`` of one GEMM (``ctm`` x ``ctn`` cluster tiles per expert) -> this CTA's work tile;
        ``(sub_m, sub_n)`` = the CTA's coordinate inside its cluster."""
        cm, cn = self.cluster_shape_mn
        rest = local // Int32(ctm)
        return make_wgrad_work_tile(
            offs=offs, expert_idx=rest // Int32(ctn), tile_m_idx=(local % Int32(ctm)) * Int32(cm) + sub_m,
            tile_n_idx=(rest % Int32(ctn)) * Int32(cn) + sub_n, cta_tile_k=self.cta_tile_shape_mnk[2],
        )

    @cute.jit
    def second_half(self, tile):
        """A 2x1 cluster's second tile of its ticket: the next N tile of the same cluster tile."""
        return WgradWorkTileInfo(expert_idx=tile.expert_idx, tile_m_idx=tile.tile_m_idx,
                                 tile_n_idx=tile.tile_n_idx + Int32(1), k_tile_count=tile.k_tile_count)

    @cute.jit
    def set_cutoff(self, started_pointer) -> None:
        """A 2x1 cluster, before each claim: leave one ticket per started 2x2 cluster (none started: no cutoff)."""
        started = cute.arch.load(started_pointer, Int32, sem="relaxed", scope="gpu")
        cutoff = Int32(WorkIdExhaustedSentinel)
        if started > Int32(0):
            cutoff = Int32(self.ticket_count) - started
        self._work_id_state.max_work_id = cutoff

    @cute.jit
    def shift_expert(self, tile, delta):
        return WgradWorkTileInfo(expert_idx=tile.expert_idx + delta, tile_m_idx=tile.tile_m_idx,
                                 tile_n_idx=tile.tile_n_idx, k_tile_count=tile.k_tile_count)

    @cute.jit
    def gen_next_work(self):
        """Claim a ticket of ``[dW1][dW2]``; a dW2 tile carries ``expert_idx + e1``."""
        cm, _ = self.cluster_shape_mn
        next_work = make_wgrad_done_tile()
        ticket, self._work_id_state = claim_work_id(self._work_id_state)
        # the CTA's tile in the cluster tile; a 2x1 cluster (ranks 0, 1) starts on the first N half
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        sub_m, sub_n = rank % Int32(cm), rank // Int32(cm)
        if ticket < Int32(self.t1):
            next_work = self.gemm_tile(ticket, self.ctm1, self.ctn1, self.offs, sub_m, sub_n)
        elif ticket < Int32(self.ticket_count):
            tile = self.gemm_tile(ticket - Int32(self.t1), self.ctm2, self.ctn2, self.offs2, sub_m, sub_n)
            next_work = self.shift_expert(tile, Int32(self.e1))
        self.current_work = next_work
        return self.current_work

    @cute.jit
    def produce_tail(self) -> None:
        # the base's super() call does not resolve on a subclass inside @cute.jit: its body, spelled out
        self._pipeline.producer_tail(self._producer_state)
        work_id_state = self._work_id_state
        if self._work_id_state.is_leader_cta:
            self._work_id_state.cluster_pipeline.producer_tail(self._work_id_state.producer_state)
        else:
            self._work_id_state = work_id_state

    def __extract_mlir_values__(self) -> list:
        return super().__extract_mlir_values__() + extract_mlir_values(self.offs2)

    def __new_from_mlir_values__(self, values: list):
        n = len(extract_mlir_values(self.offs2))
        result = super().__new_from_mlir_values__(values[: len(values) - n])
        result.offs2 = new_from_mlir_values(self.offs2, values[len(values) - n:])
        for name in ("e1", "ctm1", "ctn1", "ctm2", "ctn2", "t1", "ticket_count", "slots"):
            setattr(result, name, getattr(self, name))
        return result


def gemm_views(k, mat_a, mat_b, scale_a, scale_b, output):
    """The wgrad kernel ``__call__``'s GEMM views and TMA atoms for configuration ``k`` (dense C, static extents)."""
    singleton, zero = Int32(1), Int32(0)
    hidden, intermediate = Int32(k.hidden), Int32(k.intermediate)
    a_gemm = cute.make_tensor(
        mat_a.iterator,
        cute.make_layout((hidden, mat_a.shape[1], singleton), stride=(mat_a.stride[0], mat_a.stride[1], zero)),
    )
    b_gemm = cute.make_tensor(
        mat_b.iterator,
        cute.make_layout((intermediate, mat_b.shape[0], singleton), stride=(mat_b.stride[1], mat_b.stride[0], zero)),
    )
    sfa_gemm = cute.make_tensor(
        scale_a.iterator,
        blockscaled_utils.tile_atom_to_shape_SF(
            (Int32(scale_a.shape[0]), scale_a.shape[1] * k.ab_sf_vec_size, singleton), k.ab_sf_vec_size
        ),
    )
    sfb_gemm = cute.make_tensor(
        scale_b.iterator,
        blockscaled_utils.tile_atom_to_shape_SF(
            (Int32(scale_b.shape[0]), scale_b.shape[1] * k.ab_sf_vec_size, singleton), k.ab_sf_vec_size
        ),
    )
    c_gemm = cute.make_tensor(
        output.iterator,
        cute.make_layout(
            (hidden, intermediate, Int32(k.expert_count)), stride=(output.stride[1], output.stride[2], output.stride[0])
        ),
    )
    if cutlass.const_expr(utils.LayoutEnum.from_tensor(a_gemm).mma_major_mode() != k.a_major_mode):
        raise ValueError("mat_a layout does not match a_major_mode.")
    if cutlass.const_expr(utils.LayoutEnum.from_tensor(b_gemm).mma_major_mode() != k.b_major_mode):
        raise ValueError("mat_b layout does not match b_major_mode.")
    if cutlass.const_expr(utils.LayoutEnum.from_tensor(c_gemm) is not k.output_layout):
        raise ValueError("Output tensor layout does not match output_layout.")
    k.mainloop.materialize_codegen_members()
    (ta, aa, tb, ab, tsfa, asfa, tsfb, asfb) = k.mainloop.prepare_tma_load_params(
        a_gemm, b_gemm, sfa_gemm, sfb_gemm, override_roles=k.extension.override_roles
    )
    tma_c_atom, tma_c_tensor = k.epilogue.prepare_tma_store_params(c_gemm, override=k.extension.uses_override("c"))
    real = (
        a_gemm if cutlass.const_expr(k.extension.uses_override("a")) else None,
        b_gemm if cutlass.const_expr(k.extension.uses_override("b")) else None,
        sfa_gemm,
        sfb_gemm,
    )
    real_c = c_gemm if cutlass.const_expr(k.extension.uses_override("c")) else None
    return (ta, aa, tb, ab, tsfa, asfa, tsfb, asfb, tma_c_atom, tma_c_tensor, real, real_c)


class WgradOperands(NamedTuple):
    """One wgrad GEMM's operands, as the standalone wgrad kernel takes them (token extent = the pool capacity)."""

    a: cute.Tensor
    b: cute.Tensor
    sfa: cute.Tensor
    sfb: cute.Tensor
    out: cute.Tensor
    offs: cute.Tensor    # padded per-expert token prefix sums (device); they bound every tile


class DualWgradRole:
    """Run the same two WGrad problems on preferred and fallback clusters."""

    # the fixed recipe: tile M 512 (2-CTA, B reuse) on 2x2 clusters; the 2x1 fallback clusters run the same tiles
    mma_tiler_mnk = (512, 256, 128)
    cluster_shape_mn = (2, 2)
    fallback_cluster_shape_mn = (2, 1)

    @classmethod
    def make_wgrad_impl_desc(cls, cluster_shape_mn):
        # Fixed configurations keep TMA atoms and multicast masks static for each cluster shape.
        return ImplDesc({"mma_tiler_mnk": cls.mma_tiler_mnk, "cluster_shape_mn": cluster_shape_mn,
                         "use_2cta_instrs": True})

    def __init__(self, *, dw1_problem: ProblemDesc, dw2_problem: ProblemDesc, slots: int) -> None:
        positive_int("slots", slots)
        validate_wgrad_problems(dw1_problem, dw2_problem, self.mma_tiler_mnk[2])
        impl = self.make_wgrad_impl_desc(self.cluster_shape_mn)
        fallback = self.make_wgrad_impl_desc(self.fallback_cluster_shape_mn)
        self.dw1 = BlockScaledMoeWgradKernel(dw1_problem, impl)
        self.dw2 = BlockScaledMoeWgradKernel(dw2_problem, impl)
        self.dw1f = BlockScaledMoeWgradKernel(dw1_problem, fallback)
        self.dw2f = BlockScaledMoeWgradKernel(dw2_problem, fallback)
        self.check_shared_config()
        # what the two configurations share
        a = self.dw1
        self.threads_per_cta = a.threads_per_cta
        self.epilogue_warp_ids = a.epilogue_warp_ids
        self.epilogue_register_staging = a.epilogue_register_staging
        self.occupancy = a.occupancy
        self.smem_workspace = a._smem_workspace
        self.scheduler = DualWgradScheduler(self.dw1, self.dw2, slots=slots)
        self.device_workspace = DeviceWorkspace()   # the ticket counter (tail_reset)
        self.scheduler.register_device_workspace(self.device_workspace)
        self.device_workspace.finalize()

    def name(self) -> str:
        return self.dw1.name() + "__" + self.dw2.name()

    def check_shared_config(self) -> None:
        """The four configurations (dW1 / dW2 on 2x2 and on 2x1 clusters) run on one SMEM arena and register plan:
        same warps, pipelines, TMEM and SMEM placement; each pair also shares its cluster shape."""
        for a, b, what in ((self.dw1, self.dw2, "dW1 / dW2"), (self.dw1f, self.dw2f, "2x1 dW1 / dW2"),
                           (self.dw1, self.dw1f, "2x2 / 2x1 dW1")):
            self._check_pair(a, b, what, same_cluster=what != "2x2 / 2x1 dW1")

    @staticmethod
    def _check_pair(a, b, what: str, *, same_cluster: bool) -> None:
        for k in (a, b):
            if k.global_scale_mode != "none":
                raise NotImplementedError("wgrad role: no per-expert global scales (MXFP8 / MXFP4 operands)")
            if not isinstance(k.hidden, int) or not isinstance(k.intermediate, int):
                raise NotImplementedError("wgrad role: static hidden / intermediate only")
            if k.output_storage_mode != "dense":
                raise NotImplementedError("wgrad role: dense outputs only")
        same = {
            "threads_per_cta": (a.threads_per_cta, b.threads_per_cta),
            "epilogue_warp_ids": (a.epilogue_warp_ids, b.epilogue_warp_ids),
            "warp roles": ((a.mma_warp_id, a.tma_warp_id, a.scheduler_warp_id),
                           (b.mma_warp_id, b.tma_warp_id, b.scheduler_warp_id)),
            "cluster": (tuple(a.cluster_shape_mn),
                        tuple(b.cluster_shape_mn) if same_cluster else tuple(a.cluster_shape_mn)),
            "fallback cluster": (a.fallback_cluster_shape_mn, b.fallback_cluster_shape_mn),
            "mma tiler": (tuple(a.mainloop.mma_tiler_mnk), tuple(b.mainloop.mma_tiler_mnk)),
            "ab stages": (a.mainloop.num_ab_pipeline_stages, b.mainloop.num_ab_pipeline_stages),
            # one ab_pipeline (dW1's tx count) serves both GEMMs; per CTA, so it holds across cluster shapes
            "ab tma bytes": (a.mainloop.num_tma_load_bytes, b.mainloop.num_tma_load_bytes),
            "acc stages": (a.mainloop.num_accumulator_pipeline_stages, b.mainloop.num_accumulator_pipeline_stages),
            "tmem cols": (a.mainloop.num_tmem_alloc_cols, b.mainloop.num_tmem_alloc_cols),
            "acc tmem cols": (a.mainloop.num_accumulator_tmem_cols, b.mainloop.num_accumulator_tmem_cols),
            "sfa tmem cols": (a.mainloop.num_sfa_tmem_cols, b.mainloop.num_sfa_tmem_cols),
            "acc layout": ((str(a.epilogue.accumulator_shape), str(a.epilogue.accumulator_stride)),
                           (str(b.epilogue.accumulator_shape), str(b.epilogue.accumulator_stride))),
            "register staging": (a.epilogue_register_staging, b.epilogue_register_staging),
            "occupancy": (a.occupancy, b.occupancy),
        }
        bad = {k: v for k, v in same.items() if v[0] != v[1]}
        ws_a, ws_b = a._smem_workspace, b._smem_workspace
        place_a = {r.name: (ws_a.offset(r.name), ws_a.nbytes(r.name)) for r in ws_a.regions()}
        place_b = {r.name: (ws_b.offset(r.name), ws_b.nbytes(r.name)) for r in ws_b.regions()}
        if place_a != place_b:
            bad["smem placement"] = (place_a, place_b)
        if bad:
            raise ValueError(f"wgrad role: the {what} configurations cannot share one arena: {bad}")

    def prologue(self, local_workspace):
        """Trace-time member binding + the CTA's SMEM arena (every role addresses the same arena); returns its base."""
        for k in (self.dw1, self.dw2, self.dw1f, self.dw2f):
            k.mainloop.materialize_codegen_members()
            k.epilogue.materialize_codegen_members()
        storage = utils.SmemAllocator().allocate(self.smem_workspace.storage_class())
        smem_base = storage.buffer.data_ptr()
        self.device_workspace.assign_device_members(local_workspace)
        return smem_base

    @cute.jit
    def run_wgrad(self, v1, offs1, v2, offs2, v1f, v2f, smem_base, thread_idx, warp_idx, is_fallback_cluster):
        """The warp-specialized dW1 + dW2 body (scheduler / TMA / MMA / epilogue warps) on the allocated arena: on a
        2x2 cluster with ``dw1`` / ``dw2`` (``gemm_views`` ``v1`` / ``v2``), on a 2x1 cluster (``is_fallback_cluster``)
        with ``dw1f`` / ``dw2f`` (``v1f`` / ``v2f``). Two fixed-cluster bodies, not one mixed-CGA body (see
        ``make_wgrad_impl_desc``). Returns with the epilogue warps at 208 and the aux warps at 80 registers."""
        if is_fallback_cluster:
            self._run_body(v1f, offs1, v2f, offs2, smem_base, thread_idx, warp_idx, True)
        else:
            self._run_body(v1, offs1, v2, offs2, smem_base, thread_idx, warp_idx, False)

    @cute.jit
    def _run_body(self, v1, offs1, v2, offs2, smem_base, thread_idx, warp_idx,
                  is_fallback_cluster: cutlass.Constexpr[bool]):
        # this body's dW1 / dW2 configurations, bound at trace time (each branch of ``run_wgrad`` traces its own body;
        # configuration objects cannot be live-in values of the body's dynamic regions)
        self.g1, self.g2 = (self.dw1f, self.dw2f) if is_fallback_cluster else (self.dw1, self.dw2)
        ta1, aa1, tb1, ab1, tsfa1, asfa1, tsfb1, asfb1, tma_c_atom1, tma_c_tensor1, real1, real_c1 = v1
        ta2, aa2, tb2, ab2, tsfa2, asfa2, tsfb2, asfb2, tma_c_atom2, tma_c_tensor2, real2, real_c2 = v2
        cm, _ = self.g1.cluster_shape_mn
        rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_coord_in_cluster = (rank_in_cluster % Int32(cm), rank_in_cluster // Int32(cm), Int32(0))
        self.scheduler.assign_device_members(offs=offs1, is_fallback_cluster=is_fallback_cluster,
                                             smem_workspace=self.smem_workspace, smem_base=smem_base,
                                             device_workspace=self.device_workspace)
        self.scheduler.offs2 = offs2
        for k in (self.g1, self.g2):   # each GEMM addresses the shared arena through its own SMEM layouts
            k.mainloop.assign_device_members(k._smem_workspace, smem_base, cta_coord_in_cluster,
                                             cutlass.Boolean(False), k.hidden, k.intermediate)   # fixed clusters
            k.epilogue.assign_device_members(k.hidden, k.intermediate)

        ab_pipeline = self.g1.mainloop.create_ab_pipeline(self.smem_workspace, smem_base)
        tma_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.g1.mainloop.num_ab_pipeline_stages
        )
        mma_pipeline_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.g1.mainloop.num_ab_pipeline_stages
        )
        acc_pipeline = self.g1.mainloop.create_acc_pipeline(self.smem_workspace, smem_base)
        tmem_allocator = self.g1.mainloop.create_tmem_allocator(
            self.smem_workspace, smem_base, allocator_warp_id=self.epilogue_warp_ids[0]
        )
        pipeline_init_arrive(cluster_shape_mn=self.g1.cluster_shape_mn, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=self.g1.cluster_shape_mn)
        if cutlass.const_expr(self.epilogue_register_staging):
            if warp_idx >= len(self.epilogue_warp_ids):
                cute.arch.warpgroup_reg_dealloc(80)
        scheduler = self.scheduler
        e1 = Int32(self.g1.expert_count)

        if warp_idx == self.g1.scheduler_warp_id:
            started = self.device_workspace.ptr(DualWgradScheduler.started_region)
            if cutlass.const_expr(not is_fallback_cluster):
                if scheduler._work_id_state.is_leader_cta:
                    if thread_idx % Int32(32) == Int32(0):
                        cute.arch.atomic_add(started, Int32(1), sem="relaxed", scope="gpu")
            else:
                scheduler.set_cutoff(started)
            scheduler.gen_next_work()
            while scheduler.current_work.is_valid_tile:
                scheduler.publish_work(scheduler.current_work)
                if cutlass.const_expr(is_fallback_cluster):
                    scheduler.publish_work(scheduler.second_half(scheduler.current_work))
                    scheduler.set_cutoff(started)
                scheduler.gen_next_work()
            scheduler.publish_work(scheduler.current_work)
            scheduler.produce_tail()

        if warp_idx == self.g1.tma_warp_id:
            sched_consumer = scheduler.make_consumer()
            t1 = self.g1.mainloop.tma_setup(tma_a_tensor=ta1, tma_a_atom=aa1, tma_b_tensor=tb1, tma_b_atom=ab1,
                                         tma_sfa_tensor=tsfa1, tma_sfa_atom=asfa1, tma_sfb_tensor=tsfb1,
                                         tma_sfb_atom=asfb1, real_tensors=real1)
            t2 = self.g2.mainloop.tma_setup(tma_a_tensor=ta2, tma_a_atom=aa2, tma_b_tensor=tb2, tma_b_atom=ab2,
                                             tma_sfa_tensor=tsfa2, tma_sfa_atom=asfa2, tma_sfb_tensor=tsfb2,
                                             tma_sfb_atom=asfb2, real_tensors=real2)
            work_tile = sched_consumer.consume_work()
            while work_tile.is_valid_tile:
                if work_tile.expert_idx >= e1:
                    tma_pipeline_state = self.g2.mainloop.tma_tile(
                        scheduler.shift_expert(work_tile, -e1), ab_pipeline, tma_pipeline_state,
                        kernel_extension=self.g2.extension,
                        expert_token_offsets=offs2, **t2)
                else:
                    tma_pipeline_state = self.g1.mainloop.tma_tile(
                        work_tile, ab_pipeline, tma_pipeline_state, kernel_extension=self.g1.extension,
                        expert_token_offsets=offs1, **t1)
                work_tile = sched_consumer.consume_work()
            ab_pipeline.producer_tail(tma_pipeline_state)

        if warp_idx == self.g1.mma_warp_id:
            sched_consumer = scheduler.make_consumer()
            m1 = self.g1.mainloop.mma_setup(tmem_allocator)
            m2 = self.g2.mainloop.mma_setup(tmem_allocator, wait_alloc=False)
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.g1.mainloop.num_accumulator_pipeline_stages
            )
            work_tile = sched_consumer.consume_work()
            while work_tile.is_valid_tile:
                if work_tile.expert_idx >= e1:
                    mma_pipeline_state, acc_producer_state = self.g2.mainloop.mma_tile(
                        work_tile, ab_pipeline, mma_pipeline_state, acc_pipeline, acc_producer_state, **m2)
                else:
                    mma_pipeline_state, acc_producer_state = self.g1.mainloop.mma_tile(
                        work_tile, ab_pipeline, mma_pipeline_state, acc_pipeline, acc_producer_state, **m1)
                work_tile = sched_consumer.consume_work()
            acc_pipeline.producer_tail(acc_producer_state)

        if warp_idx < len(self.epilogue_warp_ids):
            if cutlass.const_expr(self.epilogue_register_staging):
                cute.arch.warpgroup_reg_alloc(208)
            sched_consumer = scheduler.make_consumer()
            tmem_allocator.allocate(self.g1.mainloop.num_tmem_alloc_cols)
            tmem_allocator.wait_for_alloc()
            tmem_pointer = tmem_allocator.retrieve_ptr(self.g1.acc_dtype)
            s1, acc_consumer_state = self.g1.epilogue.store_setup(
                smem_workspace=self.smem_workspace, smem_base=smem_base, tmem_ptr=tmem_pointer,
                acc_pipeline=acc_pipeline, kernel_extension=self.g1.extension, tiled_mma=self.g1.mainloop.tiled_mma,
                tma_atom_c=tma_c_atom1, output_template=tma_c_tensor1, tidx=thread_idx, real_output=real_c1)
            s2, _ = self.g2.epilogue.store_setup(
                smem_workspace=self.g2._smem_workspace, smem_base=smem_base, tmem_ptr=tmem_pointer,
                acc_pipeline=acc_pipeline, kernel_extension=self.g2.extension,
                tiled_mma=self.g2.mainloop.tiled_mma, tma_atom_c=tma_c_atom2, output_template=tma_c_tensor2,
                tidx=thread_idx, real_output=real_c2)
            work_tile = sched_consumer.consume_work()
            while work_tile.is_valid_tile:
                if work_tile.expert_idx >= e1:
                    acc_consumer_state = self.g2.epilogue.store_tile(scheduler.shift_expert(work_tile, -e1),
                                                                      acc_consumer_state, **s2)
                else:
                    acc_consumer_state = self.g1.epilogue.store_tile(work_tile, acc_consumer_state, **s1)
                work_tile = sched_consumer.consume_work()
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            tmem_allocator.relinquish_alloc_permit()
            tmem_allocator.free(tmem_pointer, self.g1.mainloop.num_tmem_alloc_cols)


__all__ = ["DualWgradRole", "WgradOperands", "gemm_views", "wgrad_descriptors"]
