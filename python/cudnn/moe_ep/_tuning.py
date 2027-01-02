# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public, semantic-preserving performance tuning for :class:`MoeEp`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AutotuneMode = Literal[
    "inference",
    "training_forward",
    "training_backward",
]

TokenBackMode = Literal[
    "epi_warps",
    "standalone_warps",
    "reuse_dispatch_warps",
]
InputDedupMode = Literal["off", "rank"]

_TOKEN_BACK_MODES = frozenset(
    {
        "epi_warps",
        "standalone_warps",
        "reuse_dispatch_warps",
    }
)
_EPI_FLAG_BATCHES = frozenset(
    {
        (4, 2),
        (1, 1),
        (1, 2),
        (1, 4),
        (2, 1),
        (2, 2),
        (2, 4),
        (4, 4),
    }
)
_TOKEN_IN_FLAG_BATCHES = frozenset({1, 2, 4, 8, 16})
_DEFAULT_SHARED_EXPERT_TOKEN_BACK_WARPS = 8
_GROUP_HINTS = frozenset({64, 128, 256, 512, 768, 1024})
_DGRAD_OPTIMIZATIONS = frozenset(
    {
        "baseline",
        "rolling",
        "rank_dedup",
        "ds3_ep4_pattern",
        "sm_specialized",
    }
)

Scheduling = Literal[
    "static",
    "atomic",
    "phase_interleave",
]

_SCHEDULINGS = frozenset(
    {
        "static",
        "atomic",
        "phase_interleave",
    }
)
_FC2_BULK_STORE_MODES = frozenset({"off", "auto"})
_FC2_BULK_STORE_STAGES = frozenset({1, 2, 4, 8})
# Forward-kernel knobs and their defaults; training backward accepts only these.
_FORWARD_KERNEL_TUNING_DEFAULTS = (
    ("scheduling", "static"),
    ("fc2_bulk_store", "off"),
    ("mixed_cga", False),
)


@dataclass(frozen=True, kw_only=True)
class MoeEpTuningConfig:
    """Validated MegaMoE performance knobs.

    These fields select scheduling and transport implementations without
    changing the public MoE mathematical contract. Every rank in an expert
    parallel group must use the same configuration.

    ``group_hint=None`` preserves the default behavior: the backend uses the
    number of hardware-resident CTA clusters, or the merged preferred-cluster
    slot count when ``mixed_cga=True``.

    ``dgrad_optimization`` applies only to training backward. ``baseline``
    preserves the default grouped schedule, ``rolling`` selects the upstream
    phase-interleaved schedule, and ``rank_dedup`` additionally enables
    rank input deduplication and asynchronous token-in flags. Its legacy
    spelling ``ds3_ep4_pattern`` selects the same kernel. Both require full
    receive capacity and representable route metadata for the supplied group.
    On Rubin SM107, both optimized schedules use M16 traversal and scaled
    FP8 conversion and require compiling for ``sm_107a``. On Blackwell SM100
    and SM103 both keep portable FP8 conversion and rolling uses M1 traversal.

    Rubin training backward also offers ``sm_specialized``. It requires a
    full receive pool and an external combine, selected by prepare_training.
    ``dfc2_role_clusters`` selects the number of clusters dedicated to dFC2.
    For N resident clusters the default is N // 2 and the range is
    ceil(N / 3) through N - 1. This preset requires manual tuning.

    On Rubin, training backward also accepts ``token_back_mode="standalone_warps"``.
    ``input_dedup_mode`` selects how backward dispatch fetches inputs. ``None``
    uses ``"rank"`` for ``rank_dedup`` and ``"off"`` otherwise.
    Explicit rank deduplication with other
    backward profiles is supported on Rubin and requires a full receive pool.

    On every architecture, ``rolling`` and ``rank_dedup`` require
    ``intermediate_size <= 3840``: their dFC2 ready mask holds at most 30 bits,
    two per 256-column intermediate tile. Training preparation raises
    ``ValueError`` for a larger intermediate size; use ``baseline`` instead.

    ``scheduling``, ``fc2_bulk_store`` and ``mixed_cga`` select forward-kernel
    implementations and apply only to inference and training forward; training
    backward keeps their defaults. ``scheduling`` picks static work
    distribution (``static``), atomic-counter work claiming (``atomic``), or
    atomic claiming with interleaved FC1/FC2 tiles (``phase_interleave``).
    ``fc2_bulk_store`` keeps per-thread FC2 output stores (``off``) or stages
    them through shared memory as bulk stores, with a kernel-chosen depth
    (``auto``) or an explicit depth of 1, 2, 4 or 8 stages. ``mixed_cga``
    launches preferred (4, 1, 1) clusters and fills the remaining SMs with
    fallback (2, 1, 1) clusters; it requires exclusive use of the GPU. On
    Blackwell SM100/SM103, ``scheduling='phase_interleave'`` is supported with
    ``token_back_mode='epi_warps'`` (enabling the rolling interleaved forward
    schedule, direct FC1/preact stores, warpgroup register rebalancing, and
    rank input deduplication when the receive pool is uncapped), while
    ``mixed_cga=True`` is declined when prepared.

    ``shared_expert_token_back_warps`` selects 2, 4 or 8 token-back warps
    per communication CTA in Rubin Shared Expert forward with MXFP8 E4M3
    operands and BF16 combine. ``None``
    selects the default of 8 for this mode.
    """

    token_back_mode: TokenBackMode = "epi_warps"
    epi_flag_batch: tuple[int, int] = (1, 1)
    token_in_flag_batch: int = 1
    group_hint: int | None = None
    dgrad_optimization: Literal[
        "baseline",
        "rolling",
        "rank_dedup",
        "ds3_ep4_pattern",
        "sm_specialized",
    ] = "baseline"
    scheduling: Scheduling = "static"
    fc2_bulk_store: Literal["off", "auto"] | int = "off"
    mixed_cga: bool = False
    input_dedup_mode: InputDedupMode | None = None
    dfc2_role_clusters: int | None = None
    shared_expert_token_back_warps: Literal[2, 4, 8] | None = None

    def __post_init__(self) -> None:
        warps = self.shared_expert_token_back_warps
        if warps is not None and (type(warps) is not int or warps not in (2, 4, 8)):
            raise ValueError("shared_expert_token_back_warps must be None, 2, 4, or 8")
        if not isinstance(self.token_back_mode, str) or self.token_back_mode not in _TOKEN_BACK_MODES:
            raise ValueError("token_back_mode must be one of " f"{tuple(sorted(_TOKEN_BACK_MODES))}, got " f"{self.token_back_mode!r}")
        if not isinstance(self.epi_flag_batch, tuple) or self.epi_flag_batch not in _EPI_FLAG_BATCHES:
            raise ValueError("epi_flag_batch must be one of " f"{tuple(sorted(_EPI_FLAG_BATCHES))}, got " f"{self.epi_flag_batch!r}")
        if isinstance(self.token_in_flag_batch, bool) or self.token_in_flag_batch not in _TOKEN_IN_FLAG_BATCHES:
            raise ValueError("token_in_flag_batch must be one of " f"{tuple(sorted(_TOKEN_IN_FLAG_BATCHES))}, got " f"{self.token_in_flag_batch!r}")
        if self.group_hint is not None and (isinstance(self.group_hint, bool) or self.group_hint not in _GROUP_HINTS):
            raise ValueError("group_hint must be None or one of " f"{tuple(sorted(_GROUP_HINTS))}, got {self.group_hint!r}")
        if not isinstance(self.dgrad_optimization, str) or self.dgrad_optimization not in _DGRAD_OPTIMIZATIONS:
            raise ValueError("dgrad_optimization must be one of " f"{tuple(sorted(_DGRAD_OPTIMIZATIONS))}, got " f"{self.dgrad_optimization!r}")
        if not isinstance(self.scheduling, str) or self.scheduling not in _SCHEDULINGS:
            raise ValueError("scheduling must be one of " f"{tuple(sorted(_SCHEDULINGS))}, got {self.scheduling!r}")
        fc2_bulk_store = self.fc2_bulk_store
        if isinstance(fc2_bulk_store, str):
            valid_fc2_bulk_store = fc2_bulk_store in _FC2_BULK_STORE_MODES
        else:
            # bool is an int subclass; True must not alias a one-stage store.
            valid_fc2_bulk_store = isinstance(fc2_bulk_store, int) and not isinstance(fc2_bulk_store, bool) and fc2_bulk_store in _FC2_BULK_STORE_STAGES
        if not valid_fc2_bulk_store:
            raise ValueError(
                "fc2_bulk_store must be one of "
                f"{tuple(sorted(_FC2_BULK_STORE_MODES))} or a stage count in "
                f"{tuple(sorted(_FC2_BULK_STORE_STAGES))}, got {fc2_bulk_store!r}"
            )
        if not isinstance(self.mixed_cga, bool):
            raise ValueError(f"mixed_cga must be a bool, got {self.mixed_cga!r}")
        if self.input_dedup_mode is not None and (not isinstance(self.input_dedup_mode, str) or self.input_dedup_mode not in ("off", "rank")):
            raise ValueError(f"input_dedup_mode must be None, 'off', or 'rank', got {self.input_dedup_mode!r}")
        sm = self.dgrad_optimization == "sm_specialized"
        k = self.dfc2_role_clusters
        if k is not None and (not sm or isinstance(k, bool) or not isinstance(k, int) or k < 1):
            raise ValueError("dfc2_role_clusters requires sm_specialized and a positive integer")
        if sm:
            if self.token_back_mode != "epi_warps":
                raise ValueError("sm_specialized requires the default token_back_mode='epi_warps'")
            if self.token_in_flag_batch != 1 or self.epi_flag_batch != (1, 1):
                raise ValueError("sm_specialized requires token_in_flag_batch=1 and epi_flag_batch=(1, 1)")
        if self._kernel_dgrad_optimization != "ds3_ep4_pattern":
            return
        if self.input_dedup_mode == "off":
            raise ValueError(f"dgrad_optimization={self.dgrad_optimization!r} requires input_dedup_mode='rank'")
        if self.token_back_mode != "epi_warps":
            raise ValueError(f"dgrad_optimization={self.dgrad_optimization!r} requires token_back_mode='epi_warps'")
        if self.epi_flag_batch not in ((1, 1), (4, 2)):
            raise ValueError(f"dgrad_optimization={self.dgrad_optimization!r} requires epi_flag_batch=(1, 1) or (4, 2)")
        if self.token_in_flag_batch != 1:
            raise ValueError(f"dgrad_optimization={self.dgrad_optimization!r} requires token_in_flag_batch=1")
        if self.group_hint is not None:
            raise ValueError(f"dgrad_optimization={self.dgrad_optimization!r} requires group_hint=None")
        object.__setattr__(self, "epi_flag_batch", (4, 2))

    @property
    def _kernel_dgrad_optimization(self) -> Literal["baseline", "rolling", "ds3_ep4_pattern", "sm_specialized"]:
        """Keep the original internal preset name for cache and autotune compatibility."""
        return "ds3_ep4_pattern" if self.dgrad_optimization == "rank_dedup" else self.dgrad_optimization

    @property
    def _effective_input_dedup_mode(self) -> InputDedupMode:
        if self.input_dedup_mode is not None:
            return self.input_dedup_mode
        return "rank" if self._kernel_dgrad_optimization == "ds3_ep4_pattern" else "off"


@dataclass(frozen=True)
class MoeEpAutotuneCandidateResult:
    """Measured slow-rank latency for one successfully evaluated candidate."""

    tuning: MoeEpTuningConfig
    latency_ms: float
    samples_ms: tuple[float, ...]


@dataclass(frozen=True)
class MoeEpAutotuneResult:
    """Winner and measurements produced by one explicit tuning sweep."""

    mode: AutotuneMode
    winner: MoeEpTuningConfig
    candidates: tuple[MoeEpAutotuneCandidateResult, ...]

    @property
    def evaluated_candidates(self) -> int:
        return len(self.candidates)


__all__ = [
    "MoeEpAutotuneCandidateResult",
    "MoeEpAutotuneResult",
    "MoeEpTuningConfig",
]
