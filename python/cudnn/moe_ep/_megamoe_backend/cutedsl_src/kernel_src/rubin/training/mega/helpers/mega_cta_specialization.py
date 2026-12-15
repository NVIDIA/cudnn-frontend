# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Communication-cluster split of the Rubin training forward GLU MegaMoE (``comm_clusters``).

Dedicated comm clusters run token_in / token_back; every other cluster runs only the GEMMs.
With a mixed-CGA launch the comm columns can take the 2x1 fallback cluster slots first
(``comm_prefer_fallback``), keeping the 4x1 weight-multicast clusters for the GEMM.
"""

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32

from ......api import OptionalRequirement
from ......communication.nvlink_domain.token_comm_cta_mainloop import TokenCommCtaMainloop
from ......communication.nvlink_domain.token_comm_deterministic import TokenCommDeterministic
from ......helpers.smem_workspace import SmemWorkspace


class MegaCtaSpecializationMixin:
    """Dedicated comm clusters for ``Sm107GluThreeStageKernel`` (the CTA-Sp stages).

    Overrides the fused mega kernel's token-comm hooks (``_init_comm_ctas``,
    ``_token_comm_impl_extra``, ``_build_token_comm_smem``): the comm CTAs run token_in on
    warps [0, comm_warps[0]) and token_back on the next comm_warps[1] warps; the GEMM CTAs
    run no transfer work and carry no token_comm SMEM.
    """

    @classmethod
    def impl_desc_require(cls):
        return {
            **super().impl_desc_require(),
            "comm_clusters": int,
            "comm_warps": tuple,
            "comm_stage_depths": OptionalRequirement(tuple),
            # Mixed CGA: place the comm columns on the fallback (2x1) cluster slots first, so the
            # GEMM keeps the preferred (4x1, weight-multicast) clusters.
            "comm_prefer_fallback": OptionalRequirement(bool),
        }

    @staticmethod
    def comm_impl_desc_fields(
        comm_clusters: int,
        comm_warps: Tuple[int, int],
        comm_stage_depths: Optional[Tuple[int, int]] = None,
        comm_prefer_fallback: bool = False,
    ) -> dict:
        """The ``ImplDesc`` fields of the comm-cluster split (absent optional fields == default)."""
        return {
            "comm_clusters": comm_clusters,
            "comm_warps": tuple(comm_warps),
            **({"comm_stage_depths": tuple(comm_stage_depths)} if comm_stage_depths else {}),
            **({"comm_prefer_fallback": True} if comm_prefer_fallback else {}),
        }

    def _init_comm_ctas(
        self,
        impl_desc,
        *,
        launch_cluster_count: int,
        token_back_mode: str,
        load_balance_mode: str,
    ) -> None:
        self.comm_clusters = impl_desc["comm_clusters"]
        self.comm_warps = tuple(impl_desc["comm_warps"])
        self.comm_stage_depths = tuple(impl_desc.get("comm_stage_depths") or (1, 1))
        self.comm_prefer_fallback = bool(impl_desc.get("comm_prefer_fallback") or False)
        self.compute_cluster_count = launch_cluster_count - self.comm_clusters
        # The comm CTAs walk token_back statically.
        self.token_back_schedule_mode = "static"
        for name, value in (
            ("launch_cluster_count", launch_cluster_count),
            ("comm_clusters", self.comm_clusters),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be a Python int, got {value!r}.")
        if not 0 < self.comm_clusters < launch_cluster_count:
            raise ValueError(
                "comm_clusters must be positive and leave at least one compute cluster."
            )
        if len(self.comm_stage_depths) != 2 or any(
            isinstance(depth, bool)
            or not isinstance(depth, int)
            or not 1 <= depth <= 32
            for depth in self.comm_stage_depths
        ):
            raise ValueError(
                "comm_stage_depths must be two ints in [1, 32], one phase bit per stage."
            )
        if len(self.comm_warps) != 2 or any(
            isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in self.comm_warps
        ):
            raise ValueError(f"comm_warps must be two positive ints, got {self.comm_warps}.")
        if token_back_mode != "standalone_warps":
            raise ValueError("Dedicated comm clusters require token_back_mode='standalone_warps'.")
        # The GEMM CTAs run no token_back warps. The comm CTAs may need more warps than the GEMM
        # CTAs; _setup_attributes recomputes the GEMM-side count, so keep this floor or warps
        # >= 16 of the comm CTAs never launch.
        comm_cta_warps = sum(self.comm_warps)
        self._comm_cta_threads = 32 * comm_cta_warps
        self.threads_per_cta = 32 * max(
            len(self.epilogue_warp_id) + 4 + len(self.dispatch_warp_id), comm_cta_warps
        )

    def _token_comm_impl_extra(self) -> dict:
        return {
            **super()._token_comm_impl_extra(),
            "comm_cta_count": (
                self.comm_clusters
                * self.cluster_shape_mn[0]
                * self.cluster_shape_mn[1]
            ),
            "comm_warps": self.comm_warps,
            "comm_stage_depths": self.comm_stage_depths,
        }

    def _build_token_comm_smem(self) -> None:
        """The comm CTAs lay their own workspace over the whole dynamic SMEM; the GEMM CTAs
        carry no token_comm SMEM at all."""
        self._comm_cta_mainloop = TokenCommCtaMainloop(self.token_comm, token_back_on_compute_ctas=False)
        comm_ws = SmemWorkspace(base_alignment=16)
        self._comm_cta_mainloop.register_smem_regions(comm_ws)
        comm_ws.finalize(max_bytes=self.smem_capacity)
        self._comm_smem_workspace = comm_ws
        self.tc_smem_ws = None
        self._token_comm_smem_bytes = 0

    def _comm_fallback_layout(self):
        """(preferred slots P, comm slots taken from the preferred range E, comm slots at the tail T).

        Mixed-CGA launches place the fallback cluster slots after the preferred ones
        (z >= P). With ``comm_prefer_fallback`` the comm columns take the last T = min(CC, Z - P)
        slots and spread the remaining E = CC - T evenly over the preferred range.
        """
        if not self.comm_prefer_fallback:
            return None
        preferred = getattr(self, "preferred_cluster_count", None)
        if preferred is None or not 0 < preferred <= self.launch_cluster_count:
            raise ValueError("comm_prefer_fallback requires a mixed-CGA launch with preferred_cluster_count.")
        tail = min(self.comm_clusters, self.launch_cluster_count - preferred)
        return preferred, self.comm_clusters - tail, tail

    @cute.jit
    def _is_dispatch_cta(self, cluster_idx):
        layout = self._comm_fallback_layout()
        if cutlass.const_expr(layout is None):
            return (
                cluster_idx * Int32(self.comm_clusters)
            ) % Int32(self.launch_cluster_count) < Int32(self.comm_clusters)
        preferred, extra, tail = layout
        is_comm = cluster_idx >= Int32(self.launch_cluster_count - tail)
        if cutlass.const_expr(extra > 0):
            if cluster_idx < Int32(preferred):
                is_comm = (cluster_idx * Int32(extra)) % Int32(preferred) < Int32(extra)
        return is_comm

    @cute.jit
    def _compute_cluster_ordinal(self, cluster_idx):
        layout = self._comm_fallback_layout()
        if cutlass.const_expr(layout is None):
            preceding_dispatch = (
                cluster_idx * Int32(self.comm_clusters)
                + Int32(self.launch_cluster_count - 1)
            ) // Int32(self.launch_cluster_count)
            return cluster_idx - preceding_dispatch
        preferred, extra, tail = layout
        # GEMM slots past the preferred range follow all E preferred-range comm slots.
        ordinal = cluster_idx - Int32(extra)
        if cluster_idx < Int32(preferred):
            ordinal = cluster_idx - (cluster_idx * Int32(extra) + Int32(preferred - 1)) // Int32(preferred)
        return ordinal

    @cute.jit
    def _dispatch_cta_ordinal(self, cluster_idx, physical_cta_offset):
        layout = self._comm_fallback_layout()
        if cutlass.const_expr(layout is None):
            slot = (
                cluster_idx * Int32(self.comm_clusters)
            ) // Int32(self.launch_cluster_count)
            return slot * Int32(self.cluster_shape_mn[0]) + physical_cta_offset
        preferred, extra, tail = layout
        tail_begin = self.launch_cluster_count - tail
        slot = Int32(extra) + cluster_idx - Int32(tail_begin)
        if cluster_idx < Int32(preferred):
            slot = (cluster_idx * Int32(extra)) // Int32(preferred)
        return slot * Int32(self.cluster_shape_mn[0]) + physical_cta_offset

    def _cta_split_name_suffix(self) -> str:
        return (
            f"_commc{self.comm_clusters}_"
            f"commw{self.comm_warps[0]}x{self.comm_warps[1]}_"
            f"commd{self.comm_stage_depths[0]}x{self.comm_stage_depths[1]}_"
            f"tbchunk{TokenCommDeterministic.standalone_chunk_bytes}"
            + ("_commfb" if self.comm_prefer_fallback else "")
        )


__all__ = ["MegaCtaSpecializationMixin"]
