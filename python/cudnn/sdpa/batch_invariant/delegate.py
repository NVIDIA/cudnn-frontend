# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/attention/batch_invariant/wrappers.py (4240c662f91c).

"""The planner state behind ``cudnn.ops.{decode_paged,prefill_paged,prefill_ragged}_{plan,forward}``.

One :class:`BatchInvariantAttention` per plan: ``kind`` is ``"decode"`` (paged KV, ``q_len_per_req`` query tokens per
request), ``"prefill"`` (paged KV, packed query rows) or ``"ragged"`` (K / V packed along the token dimension). ``plan``
checks every input against the class and raises :class:`~cudnn.sdpa.batch_invariant.support.BatchInvariantUnsupportedError`
for anything outside it (nothing falls back), then builds the engine's work-unit tables (``engine.plan_attention``);
``run`` checks the tensors against the plan and launches it (``engine.run_attention``).

What a row sees (the mask mode, a class dimension):

- causal (the default): a token sees the keys at or before its bottom-right aligned position, optionally within
  ``window_left`` keys; a token's output bits depend on its KV position, its head and the window alone, so a request cut
  into chunks (each later chunk over the keys cached so far) reproduces the one-shot bits, and decode, paged prefill and
  ragged prefill compute the same bits for the same token;
- non-causal (``causal=False``; on the decode kind only with ``q_len_per_req > 1``): every token of a request sees the
  request's whole key range, so its bits depend on its request's key count and its head; no window;
- explicit key set (a custom mask on the prefill kinds): a token sees its own mask row (ANDed with the window); a row
  without a visible key outputs zeros and an LSE of ``-inf``. The masks are snapshotted at ``plan``.

The KV cache formats (``kv_data_type``), with bf16 queries and output in every class:

- ``torch.bfloat16``: the bf16 class;
- ``torch.float8_e4m3fn`` / ``torch.float8_e5m2``: the fp8-KV classes, with the per-tensor ``k_scale`` / ``v_scale`` of
  ``run`` in the declared chain ``c = fp32(sm_scale * k_scale * log2 e)`` and one ``mul.rn`` by ``v_scale`` before the
  output rounding; with ``use_token_head_sf=True`` the token-head-scale classes instead, whose ``kv_cache_sf=(k_sf, v_sf)``
  are float32 tensors of the cache's shape minus the head dim (one scale per token and KV head, any strides): the score of
  key ``j`` is ``mul.rn(S_j, k_sf_j)`` and its PV operand ``cvt.rn.bf16(mul.rn(p_j, v_sf_j))``;
- ``torch.uint8``: the NVFP4-KV class over the packed cache (``head_dim // 2`` bytes per row) with the e4m3 block scales
  ``kv_cache_sf`` (``head_dim // 16`` per row). The K block scales are linear; the V block scales are linear, or with
  ``v_sf_swizzled=True`` in the 4-token swizzle of a paged cache. The bytes cannot tell the two layouts apart: the caller
  states it.

A unit ``k_scale`` / ``v_scale`` (``None`` or exactly ``1.0``) is accepted by every class; other values only by the
per-tensor low-bit classes. A scale is a Python number or a one-element floating-point tensor; a device tensor is read
back once per tensor version (``scales.resolve_scale``), and a run captured into a CUDA graph must have seen it before the
capture. Custom masks are bf16-KV only.

Members of every class: ``return_lse`` returns the fp32 LSE of the ``(m, l)`` that normalise the output, ``(total_q,
num_qo_heads)`` in base 2 (``lse_base="log2"``) or base e (``"ln"``: one declared multiply by ``fp32(ln 2)``), or the
``(num_qo_heads, total_q)`` copy (``lse_layout="HN"``); the output bits are the same with and without it. ``sinks``, an
fp32 ``(num_qo_heads,)`` tensor of per-head sink logits (natural-log units of the scaled score), adds one virtual key of
zero value per head, merged once after the row's last chunk; the LSE includes it. ``has_sinks`` at ``plan`` declares
whether every run of the plan brings sinks (``None``: each run chooses). The explicit-key-set class has no sink member.

A decode request without pages is a null request: no unit, and its rows hold zeros and an LSE of ``-inf`` (with sinks, the
LSE of the sink alone). A request with fewer keys than query tokens is refused under the causal class, a request with
query tokens and no key under the others.

Fixed launches (``graph`` is True, the paged kinds): the kernel, the grid and the tables' addresses are fixed at the first
plan (``engine.FixedLaunch``), the caller's page-table buffers (``bind_graph_buffers``) are what the captured kernels read,
and every later plan writes the new batch into the same tables, so one CUDA-graph capture of ``run`` replays any later plan
with the bits of an eager call on the same batch. Frozen at the first plan: the batch size (decode) or the request slots and
the row capacity (prefill), ``q_len_per_req``, the heads, the head dim, the page size, the window, ``sm_scale``, the mask
mode, the KV cache format and ``v_sf_swizzled``; from the first ``run``: the LSE mode, the presence of sinks and the
per-tensor low-bit scales. A custom mask under a fixed launch needs the caller's mask buffer, which then selects the
explicit-key-set class for the plan's lifetime; every plan packs its key bits there on the device.

A plan's table copies are stream-ordered work of the stream ``plan`` runs on (non-blocking unless ``non_blocking=False``);
a run on another stream must wait for it. Two runs of one plan must be stream-ordered: the split-KV partials in the
workspace and the arrival counters are single-use per launch.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch

from . import engine, scales
from .spec import (
    HEAD_DIMS,
    LSE_BASES,
    MASK_CAUSAL,
    MASK_KEY_SET,
    MASK_NON_CAUSAL,
    TH_KV_FMTS,
    mask_mode_of_causal,
    scale_log2,
)
from .spec import class_name as _class_name
from .support import ATTENTION_ARCHS, check_device, unsupported

CLASS = "attention.bf16"
#: The KV cache dtypes of the attention classes: bf16 (the bf16 class), the two fp8 formats (the fp8-KV classes) and the
#: packed NVFP4 bytes (the NVFP4-KV class, block scales in ``kv_cache_sf``).
KV_DTYPES = {
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
    torch.float8_e5m2: "e5m2",
    torch.uint8: "nvfp4",
}
if hasattr(torch, "float4_e2m1fn_x2"):
    KV_DTYPES[torch.float4_e2m1fn_x2] = "nvfp4"
_SF_BLOCK = 16
_MAX_PAGE = 128


#: The name of the family in a typed error raised before the KV cache format (hence the class) of a plan is known.
FAMILY = "attention"


def _per_tensor(kv_fmt: str) -> bool:
    """Whether the format's class takes the per-tensor ``k_scale`` / ``v_scale`` as operands (a low-bit class without
    per-(token, head) scales)."""
    return kv_fmt != "bf16" and kv_fmt not in TH_KV_FMTS


def _plan_scale_log2(sm_scale: float) -> float:
    """``scale_log2(sm_scale)``, or ``inf`` beyond the binary32 range: a per-tensor low-bit class may plan such a scale,
    since it forms its constant with ``k_scale`` at ``run()``."""
    try:
        return scale_log2(sm_scale)
    except OverflowError:
        return math.inf


def _dtype(x, name: str, cls: str) -> torch.dtype:
    """A ``plan()`` dtype argument (a ``torch.dtype``, a torch dtype name, or None for bf16); anything that does not name a torch
    dtype raises the typed error of ``cls``."""
    from .support import canonicalize_torch_dtype

    if x is None:
        return torch.bfloat16
    try:
        dt = canonicalize_torch_dtype(x)
    except (AttributeError, TypeError):
        dt = None
    if not isinstance(dt, torch.dtype):
        raise unsupported(cls, f"{name} {x!r}", "a torch.dtype or the name of one (e.g. torch.uint8)")
    return dt


class BatchInvariantAttention:
    """The planner state of one plan: ``kind`` is ``"decode"`` (paged KV, one or more query tokens per request),
    ``"prefill"`` (paged KV) or ``"ragged"`` (the K / V of every request packed along the token dimension). With
    ``use_cuda_graph`` (the paged kinds) every plan after the first is written into the first plan's fixed launch."""

    CLASS = CLASS

    # an instance outside a fixed launch: the graph-mode state of __init__ at its defaults
    graph: bool = False
    _causal: bool = True
    _kv_buffers: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    _fixed: Optional[engine.FixedLaunch] = None
    _frozen_plan: Optional[tuple] = None
    _frozen_run: Optional[tuple] = None
    _has_sinks: Optional[bool] = None
    _qo_buffer: Optional[torch.Tensor] = None
    _max_rows: Optional[int] = None
    _mask_buffer: Optional[torch.Tensor] = None
    _masked: bool = False
    _frozen_scales: Optional[Tuple[float, float]] = None

    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str,
        kind: str,
        use_cuda_graph: bool = False,
        grow_workspace: bool = False,
    ) -> None:
        """``grow_workspace``: the workspace is the plan's own, so an eager plan whose split units need more partials space
        than it holds replaces it with one of the needed size instead of planning fused units."""
        assert kind in ("decode", "prefill", "ragged"), kind
        if use_cuda_graph and kind == "ragged":
            raise unsupported(
                CLASS,
                "a fixed launch (cuda_graph=True) of a ragged prefill plan",
                "capturing a ragged plan's forward after the plan: a replay reproduces the planned batch, a new plan needs "
                "a new capture (the paged decode and prefill plans take cuda_graph=True)",
            )
        if kv_layout not in ("NHD", "HND"):
            raise unsupported(CLASS, f"kv_layout {kv_layout!r}", '"NHD" or "HND"')
        check_device(float_workspace_buffer.device, CLASS, ATTENTION_ARCHS)
        self.kind = kind
        self.kv_layout = kv_layout
        self.device = float_workspace_buffer.device
        self.workspace = float_workspace_buffer
        self.reset_workspace(float_workspace_buffer)
        self._planned: Optional[engine._Planned] = None
        self._config: Optional[engine.AttnConfig] = None
        self._kv_indptr: Optional[torch.Tensor] = None
        self._kv_indices: Optional[torch.Tensor] = None
        self._sm_scale: Optional[float] = None
        self._scale_log2 = 0.0
        self._window_left = -1
        self._causal = True  # the planned class is not the non-causal one (the ``causal`` of a plan without a mask)
        self._total_q = 0
        self._heads: Tuple[int, int, int] = (0, 0, 0)
        self._page = 1
        self._max_page = -1  # the largest page index the plan references (paged kinds)
        self._total_kv = 0  # the planned packed token count (ragged)
        self._masked = False  # the current plan runs the explicit-key-set class
        self._kv_fmt = "bf16"  # the planned KV cache format (spec.KV_FMTS): the class the plan belongs to
        self._kv_dtype = torch.bfloat16
        self._v_sf_swizzled = False  # the planned layout of an NVFP4 cache's V block scales (engine.check_v_sf_layout)
        # a fixed launch: the caller's persistent page-table buffers, the fixed launch of the first plan and
        # what the first run() asked for
        self.graph = bool(use_cuda_graph)
        self._kv_buffers = None
        self._fixed = None
        self._frozen_plan = None
        self._frozen_run = None
        # the softmax constant and the value scale of the first run() of a per-tensor low-bit KV plan (launch constants of
        # the captured kernels)
        self._frozen_scales = None
        self._has_sinks = None  # the sinks declaration of a fixed launch's plans
        self._qo_buffer = None
        self._max_rows = None  # the packed query rows a plan may hold (prefill)
        self.grow_workspace = bool(grow_workspace) and not self.graph

    def bind_graph_buffers(
        self,
        paged_kv_indptr_buffer: torch.Tensor,
        paged_kv_indices_buffer: torch.Tensor,
        paged_kv_last_page_len_buffer: torch.Tensor,
        qo_indptr_buffer: Optional[torch.Tensor] = None,
        max_total_num_rows: Optional[int] = None,
        custom_mask_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        """The page-table buffers of a fixed launch (with the prefill kind's ``qo_indptr_buffer`` and
        ``max_total_num_rows``): ``plan()`` refreshes them and the captured kernels read the KV offsets and page indices in
        place, so they are int32 tensors on the plan's device. ``custom_mask_buffer`` (the prefill kind): a plan bound to
        the mask buffer runs custom masks for its lifetime -- every ``plan()`` brings one, and the captured kernels read the
        work-unit rows and the masks' key bits from that buffer (a contiguous uint8 tensor on the device, whose size is the
        capacity)."""
        assert self.graph
        if custom_mask_buffer is not None:
            if self.kind != "prefill":
                raise unsupported(
                    CLASS,
                    f"custom_mask_buffer on a {self.kind} plan",
                    "custom masks on the paged prefill plan",
                )
            t = custom_mask_buffer
            if not isinstance(t, torch.Tensor) or t.dtype != torch.uint8 or t.device != self.device or t.dim() != 1 or not t.is_contiguous():
                raise unsupported(
                    CLASS,
                    "custom_mask_buffer of "
                    + (f"dtype {t.dtype}, shape {tuple(t.shape)} on {t.device}" if isinstance(t, torch.Tensor) else f"type {type(t).__name__}"),
                    f"a contiguous one-dimensional uint8 buffer on {self.device}",
                )
            # every plan writes the key bits there and the page table into the other buffers, and the captured kernels read
            # both: a mask buffer that shares bytes with one of them, or with the workspace the launch stores its partials
            # in, would be overwritten between the plan and the replay (disjoint slices of one allocation are fine, as is
            # one mask buffer shared by several plans)
            for name, other in (
                ("kv_indptr_buffer", paged_kv_indptr_buffer),
                ("kv_indices_buffer", paged_kv_indices_buffer),
                ("kv_last_page_len_buffer", paged_kv_last_page_len_buffer),
                ("qo_indptr_buffer", qo_indptr_buffer),
                ("the workspace", self.workspace),
            ):
                if isinstance(other, torch.Tensor) and engine._overlaps_any(t, (other,)):
                    raise unsupported(
                        CLASS,
                        f"custom_mask_buffer that shares bytes with {name}",
                        "a mask buffer whose byte span is disjoint from the plan's other buffers",
                    )
        self._mask_buffer = custom_mask_buffer
        self._qo_buffer = qo_indptr_buffer
        self._max_rows = max_total_num_rows
        for name, t in (
            ("the KV indptr buffer", paged_kv_indptr_buffer),
            ("the KV page-index buffer", paged_kv_indices_buffer),
            ("the KV last-page-length buffer", paged_kv_last_page_len_buffer),
            ("the query indptr buffer", qo_indptr_buffer),
        ):
            if t is None:
                continue
            if t.dtype != torch.int32 or t.device != self.device or t.dim() != 1 or not t.is_contiguous():
                raise unsupported(
                    CLASS,
                    f"{name} of dtype {t.dtype}, shape {tuple(t.shape)} on {t.device}",
                    f"a contiguous one-dimensional int32 buffer on {self.device}",
                )
        self._kv_buffers = (
            paged_kv_indptr_buffer,
            paged_kv_indices_buffer,
            paged_kv_last_page_len_buffer,
        )

    def reset_workspace(self, float_workspace_buffer: torch.Tensor) -> None:
        """The workspace the next ``plan()`` sizes its split-KV partials in (the current plan keeps the buffer it was built
        in)."""
        if float_workspace_buffer.device != self.device:
            raise unsupported(
                CLASS,
                f"a workspace on {float_workspace_buffer.device}",
                f"a workspace on the plan's device {self.device}",
            )
        if getattr(self, "_fixed", None) is not None:
            raise unsupported(
                CLASS,
                "a new workspace after the first plan of a fixed launch",
                "the workspace the fixed launch was built in (a captured graph holds its address)",
            )
        if float_workspace_buffer.data_ptr() % 16:
            raise unsupported(
                CLASS,
                "a workspace that is not 16-byte aligned",
                "a 16-byte-aligned workspace",
            )
        if self._mask_buffer is not None and engine._overlaps_any(self._mask_buffer, (float_workspace_buffer,)):
            # the rule of bind_graph_buffers, for a workspace given later: a launch stores its partials there
            raise unsupported(
                CLASS,
                "a workspace that shares bytes with custom_mask_buffer",
                "a workspace whose byte span is disjoint from the mask buffer",
            )
        self.workspace = float_workspace_buffer

    def workspace_bytes(
        self,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: torch.Tensor,
        kv_last_page_len: Optional[torch.Tensor],
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        window_left: int = -1,
        q_len_per_req: int = 1,
        *,
        causal: bool = True,
        masked: bool = False,
        packed: bool = False,
        kv_data_type=None,
    ) -> int:
        """The workspace bytes the split-KV plan of this batch needs (0 when every unit is fused; a smaller buffer makes
        ``plan()`` fall back to fused units, which cost parallelism, never bits). ``causal`` and ``masked`` (keyword-only)
        say what a row of the plan will see, as ``plan()`` decides it (``_check_mask_mode``): ``masked`` for a plan with a
        custom mask (the explicit-key-set class spans every request's whole key range; ``causal`` is not read), else
        ``causal`` selects the causal or the non-causal class.
        ``kv_data_type``: the KV cache dtype the batch will be planned with (``None``: bf16); the low-bit classes plan with
        their own default configuration."""
        D = self._check_head_dim(head_dim)
        self._check_heads(num_qo_heads, num_kv_heads)
        page_size = self._check_page_size(page_size)
        if packed and self.graph:
            # the size of a plan that plan() refuses is refused as well
            raise unsupported(
                CLASS,
                "packed_custom_mask on a fixed launch",
                "the unpacked custom_mask (its bits are packed on the device at every plan)",
            )
        mask_mode, window_left = self._check_mask_mode(causal, window_left, masked)
        qo_host, kv_host = self._host_offsets(qo_indptr, kv_indptr, q_len_per_req)
        last_host = None
        if self.kind != "ragged":
            if kv_last_page_len is None:
                raise unsupported(
                    CLASS,
                    "a paged plan without kv_last_page_len",
                    "the paged KV CSR triple",
                )
            last_host = self._host_last_page_len(kv_last_page_len, kv_host.numel() - 1, page_size)
        self._check_requests(
            qo_host,
            kv_host,
            last_host,
            page_size,
            mask_mode,
            self.kind == "decode",
        )
        # every low-bit format plans with the same configuration; a dtype the classes do not take is plan()'s to refuse
        kv_fmt = KV_DTYPES.get(_dtype(kv_data_type, "kv_data_type", FAMILY), "bf16")
        return engine.workspace_bytes(
            qo_host,
            kv_host,
            last_host,
            num_qo_heads,
            num_kv_heads,
            D,
            page_size,
            window_left,
            engine.default_config(D=D, kv_fmt=kv_fmt),
            self.device,
            ragged=self.kind == "ragged",
            mask_mode=mask_mode,
            null_requests=self.kind == "decode",
        )

    # ------------------------------------------------------------------ the checks plan() and workspace_bytes() share
    @staticmethod
    def _check_head_dim(head_dim: int) -> int:
        D = int(head_dim)
        if D not in HEAD_DIMS:
            raise unsupported(CLASS, f"head_dim {D}", f"head dims {list(HEAD_DIMS)}")
        return D

    @staticmethod
    def _check_heads(num_qo_heads: int, num_kv_heads: int) -> None:
        if num_kv_heads <= 0 or num_qo_heads < num_kv_heads or num_qo_heads % num_kv_heads:
            raise unsupported(
                CLASS,
                f"{num_qo_heads} query heads over {num_kv_heads} KV heads",
                "num_qo_heads a positive multiple of num_kv_heads",
            )
        g = num_qo_heads // num_kv_heads
        if g > 128:
            raise unsupported(CLASS, f"a GQA group of {g}", "at most 128 query heads per KV head")

    def _check_page_size(self, page_size: int) -> int:
        """The planner's page size: 1 for the ragged layout, else the caller's (a power of two up to ``_MAX_PAGE``)."""
        if self.kind == "ragged":
            page_size = 1
        if page_size < 1 or page_size > _MAX_PAGE or page_size & (page_size - 1):
            raise unsupported(CLASS, f"page_size {page_size}", f"a power of two up to {_MAX_PAGE}")
        return page_size

    def _check_mask_mode(self, causal: bool, window_left: Optional[int], masked: bool = False) -> Tuple[str, int]:
        """The plan's mask mode (``spec.MASK_MODES``) and the window as the planner takes them -- THE mapping of the plan
        arguments onto the mode: a custom mask selects the ``key_set`` mode whatever ``causal`` says (the mask replaces the
        position-derived keys), and without one ``causal`` selects the causal or the non-causal mode. A window belongs to
        every mode but the non-causal one."""
        if window_left is None:
            window_left = -1
        window_left = int(window_left)
        if window_left < -1:
            raise unsupported(
                CLASS,
                f"window_left {window_left}",
                "window_left >= 0, or -1 for no window",
            )
        if masked:
            return MASK_KEY_SET, window_left
        if not causal and window_left >= 0:
            # a symmetric window over a non-causal row would be a further class; the non-causal class sees every key
            raise unsupported(
                CLASS,
                f"window_left {window_left} with causal=False",
                "the whole key range under the non-causal class (a window belongs to the causal class)",
            )
        return mask_mode_of_causal(bool(causal)), window_left

    def _host_offsets(
        self,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: torch.Tensor,
        q_len_per_req: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The query and KV offsets on the host as int64 (decode: ``q_len_per_req`` query tokens per request), checked for
        the planner: one KV range per request, non-negative offsets below 2^31, query rows from row 0."""
        if self.kind == "decode":
            if q_len_per_req < 1:
                raise unsupported(
                    CLASS,
                    f"q_len_per_req {q_len_per_req}",
                    "at least one query token per request",
                )
            batch = int(kv_indptr.numel()) - 1
            qo_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device="cpu") * int(q_len_per_req)
        else:
            if qo_indptr is None:
                raise unsupported(CLASS, "a plan without qo_indptr", "the packed query offsets")
        kv_host = kv_indptr.to("cpu", non_blocking=False).to(torch.int64)
        qo_host = qo_indptr.to("cpu", non_blocking=False).to(torch.int64)
        if bool((kv_host < 0).any()):
            raise unsupported(
                CLASS,
                f"a negative kv_indptr entry ({int(kv_host.min())})",
                "non-negative KV offsets",
            )
        if qo_host.numel() != kv_host.numel():
            raise unsupported(
                CLASS,
                f"{qo_host.numel() - 1} query requests over {kv_host.numel() - 1} KV requests",
                "one KV range per request",
            )
        if qo_host.numel() and int(qo_host[0]) != 0:
            raise unsupported(
                CLASS,
                f"qo_indptr starting at {int(qo_host[0])}",
                "qo_indptr[0] == 0 (the packed query rows start at row 0)",
            )
        if kv_host.numel() and int(kv_host[-1]) >= 2**31:
            raise unsupported(
                CLASS,
                f"kv_indptr[-1] = {int(kv_host[-1])}",
                "page-table offsets below 2^31 (the kernels read them as int32)",
            )
        return qo_host, kv_host

    @staticmethod
    def _host_last_page_len(kv_last_page_len: torch.Tensor, n_requests: int, page_size: int) -> torch.Tensor:
        last_host = kv_last_page_len.to("cpu", non_blocking=False).to(torch.int64)
        if last_host.numel() != n_requests:
            raise unsupported(
                CLASS,
                f"kv_last_page_len of {last_host.numel()} entries for {n_requests} requests",
                "one last-page length per request",
            )
        if bool(((last_host < 0) | (last_host > page_size)).any()):
            raise unsupported(
                CLASS,
                "a kv_last_page_len outside 0..page_size",
                f"last-page lengths in 0..{page_size}",
            )
        return last_host

    @staticmethod
    def _check_requests(
        qo_host: torch.Tensor,
        kv_host: torch.Tensor,
        last_host: Optional[torch.Tensor],
        page_size: int,
        mask_mode: str,
        null_requests: bool = False,
    ) -> Tuple[list, list]:
        """Every request's query and key counts against the planned class (``last_host`` is ``None`` for the ragged layout,
        whose ``kv_host`` holds token offsets): the causal class needs ``kv_len >= q_len`` (bottom-right positions), the
        non-causal and the explicit-key-set class a key for every request with query tokens. Returns the
        requests' ``(q_lens, kv_lens)``."""
        positional = mask_mode == MASK_CAUSAL
        kv_spans = kv_host[1:] - kv_host[:-1]  # tokens (ragged) or pages
        if last_host is None:
            kv_lens = kv_spans.tolist()
        else:
            # a request without pages has no keys, whatever its last-page entry (the planner's rule)
            kv_lens = torch.where(kv_spans > 0, (kv_spans - 1) * page_size + last_host, 0).tolist()
        q_lens = (qo_host[1:] - qo_host[:-1]).tolist()
        for i, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
            if ql < 0 or kl < 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with a decreasing qo_indptr / kv_indptr",
                    "non-decreasing offsets",
                )
            if null_requests and kl == 0:
                continue  # a decode request without keys: a null request in either mask mode (it gets no unit)
            if positional and ql > kl:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over {kl} keys",
                    "kv_len >= q_len per request (the causal class)",
                )
            if not positional and ql > 0 and kl == 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over no key",
                    "at least one key per request with query tokens "
                    + ("(a custom mask selects among the request's keys)" if mask_mode == MASK_KEY_SET else "(a non-causal row sees its request's keys)"),
                )
        return q_lens, kv_lens

    # ------------------------------------------------------------------ plan
    def plan(
        self,
        *,
        qo_indptr: Optional[torch.Tensor],
        kv_indptr: torch.Tensor,
        kv_indices: Optional[torch.Tensor],
        kv_last_page_len: Optional[torch.Tensor],
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        causal: bool,
        window_left: int,
        kv_data_type,
        sm_scale: Optional[float],
        q_len_per_req: int = 1,
        non_blocking: bool = True,
        custom_mask: Optional[torch.Tensor] = None,
        packed_custom_mask: Optional[torch.Tensor] = None,
        use_token_head_sf: bool = False,
        v_sf_swizzled: bool = False,
        has_sinks: Optional[bool] = None,
    ) -> None:
        """Plan one batch; every input outside the class raises before any work. ``has_sinks`` declares whether every
        ``run()`` of this plan is given sinks (``True`` / ``False``: a run that departs from it raises); ``None`` leaves the
        choice to each run.

        ``v_sf_swizzled`` (the NVFP4-KV class on the paged kinds) states the layout of the V block scales ``run()`` will be
        given, which the bytes cannot tell: ``False`` is the linear layout, ``True`` the 4-token swizzle
        (``engine.check_v_sf_layout``). The K block scales are linear either way. The layout is an address of the same scale
        bytes: the class, its terms and its fingerprint do not depend on it.

        The host metadata (``qo_indptr``, ``kv_indptr``, ``kv_last_page_len``) is read on the host: a device tensor is copied
        back once. The page indices are range-checked with one device readback, except on the replans of a prefill fixed
        launch (they run before every replay)."""
        D = self._check_head_dim(head_dim)
        self._check_heads(num_qo_heads, num_kv_heads)
        g = num_qo_heads // num_kv_heads
        # the KV cache format selects the class; until it is known the typed errors name the family
        kv_dtype = _dtype(kv_data_type, "kv_data_type", FAMILY)
        if kv_dtype not in KV_DTYPES:
            raise unsupported(
                FAMILY,
                f"kv_data_type {kv_dtype}",
                "a bf16, float8_e4m3fn, float8_e5m2 or uint8 (packed NVFP4) KV cache",
            )
        kv_fmt = KV_DTYPES[kv_dtype]
        if kv_fmt == "nvfp4":
            kv_dtype = torch.uint8  # the packed cache's storage dtype (a float4_e2m1fn_x2 cache is viewed as its bytes)
        cls = _class_name(kv_fmt)
        page_size = self._check_page_size(page_size)
        masked = custom_mask is not None or packed_custom_mask is not None
        if masked and self.kind == "decode":
            raise unsupported(
                CLASS,
                "a custom mask on a decode plan",
                "the causal mask with an optional sliding window, or the non-causal class",
            )
        try:
            engine.check_v_sf_layout(v_sf_swizzled, kv_fmt, self.kind == "ragged", page_size)
        except ValueError as e:
            raise unsupported(
                cls,
                f"v_sf_swizzled={v_sf_swizzled!r}",
                "False (linear V block scales) for every class, or True (the 4-token swizzle) for a packed NVFP4 cache on "
                f"the paged plans with a page size that is a multiple of {engine.V_SF_SWIZZLE_TOKENS} ({e})",
            ) from None
        if use_token_head_sf:
            if kv_fmt + "th" not in TH_KV_FMTS:
                raise unsupported(
                    cls,
                    f"use_token_head_sf with kv_data_type {kv_dtype}",
                    "per-(token, head) scales over a float8_e4m3fn or float8_e5m2 KV cache",
                )
            kv_fmt += "th"
            cls = _class_name(kv_fmt)
        mask_mode, window_left = self._check_mask_mode(causal, window_left, masked)
        if kv_fmt != "bf16" and mask_mode == MASK_KEY_SET:
            raise unsupported(
                cls,
                f"a custom mask with a {kv_dtype} KV cache" + (" and per-(token, head) scales" if kv_fmt in TH_KV_FMTS else ""),
                "a bf16 KV cache with a custom mask (the explicit-key-set class is a bf16-KV class), or this cache under " "the causal or the non-causal class",
            )
        if has_sinks and mask_mode == MASK_KEY_SET:
            raise unsupported(
                CLASS,
                "has_sinks=True with a custom mask",
                "no sinks (the explicit-key-set class has no sink member)",
            )
        if sm_scale is not None:
            try:
                if _per_tensor(kv_fmt):
                    # the class's constant is formed with k_scale: run() checks it, when the scale is known
                    engine.check_sm_scale_operand(sm_scale)
                else:
                    engine.check_sm_scale(sm_scale, None if kv_fmt == "bf16" else 1.0)
            except (ValueError, TypeError):
                raise unsupported(
                    CLASS,
                    f"sm_scale {sm_scale}",
                    "a positive finite sm_scale whose log2 scale is a nonzero binary32 number",
                ) from None
        if self.kind == "decode":
            if q_len_per_req < 1:
                raise unsupported(
                    CLASS,
                    f"q_len_per_req {q_len_per_req}",
                    "at least one query token per request",
                )
            batch = int(kv_indptr.numel()) - 1
            if self.graph:
                # the fixed launch's frozen shape
                if self._kv_buffers is None:
                    raise RuntimeError("a fixed launch needs its page-table buffers (bind_graph_buffers)")
                fixed_batch = self._kv_buffers[2].numel()
                if batch != fixed_batch:
                    raise ValueError(
                        f"the batch size of a fixed launch is fixed: this plan has {batch} requests, the launch's "
                        f"kv_last_page_len_buffer holds {fixed_batch}"
                    )
                if kv_indices is not None and kv_indices.numel() > (self._kv_buffers[1].numel()):
                    raise ValueError(f"kv_indices of {kv_indices.numel()} entries exceeds the {self._kv_buffers[1].numel()} entries of " "kv_indices_buffer")
                if self._fixed is not None and (self._fixed.q_len_per_req != int(q_len_per_req)):
                    raise ValueError(
                        "q_len_per_req is part of a fixed launch's frozen shape: " f"this plan was built with {self._fixed.q_len_per_req}, got {q_len_per_req}"
                    )
            qo_indptr = torch.arange(0, batch + 1, dtype=torch.int32, device="cpu") * int(q_len_per_req)
        else:
            if qo_indptr is None:
                raise unsupported(CLASS, "a plan without qo_indptr", "the packed query offsets")
            if self.graph:
                # the fixed launch's frozen shape
                if self._kv_buffers is None:
                    raise RuntimeError("a fixed launch needs its page-table buffers (bind_graph_buffers)")
                batch = int(qo_indptr.numel()) - 1
                fixed_batch = self._kv_buffers[2].numel()
                if batch != fixed_batch:
                    raise ValueError(
                        f"the request slots of a fixed launch are fixed: this plan has {batch} requests, the launch's "
                        f"kv_last_page_len_buffer holds {fixed_batch}"
                    )
                if kv_indices is not None and kv_indices.numel() > (self._kv_buffers[1].numel()):
                    raise ValueError(f"kv_indices of {kv_indices.numel()} entries exceeds the {self._kv_buffers[1].numel()} entries of " "kv_indices_buffer")
        # the page-table metadata is one-dimensional: refused here, before anything is planned or written (a fixed launch's
        # plan copies these into its buffers after its tables are published)
        for name, t in (
            ("qo_indptr", qo_indptr),
            ("kv_indptr", kv_indptr),
            ("kv_indices", kv_indices),
            ("kv_last_page_len", kv_last_page_len),
        ):
            if t is not None and t.dim() != 1:
                raise unsupported(
                    CLASS,
                    f"{name} of shape {tuple(t.shape)}",
                    "one-dimensional page-table metadata",
                )
        kv_indptr_host = kv_indptr.to("cpu", non_blocking=False).to(torch.int64)
        qo_host = qo_indptr.to("cpu", non_blocking=False).to(torch.int64)
        if bool((kv_indptr_host < 0).any()):
            raise unsupported(
                CLASS,
                f"a negative kv_indptr entry ({int(kv_indptr_host.min())})",
                "non-negative KV offsets",
            )
        if qo_host.numel() != kv_indptr_host.numel():
            raise unsupported(
                CLASS,
                f"{qo_host.numel() - 1} query requests over {kv_indptr_host.numel() - 1} KV requests",
                "one KV range per request",
            )
        kv_spans = kv_indptr_host[1:] - kv_indptr_host[:-1]  # tokens (ragged) or pages
        if self.graph and self.kind == "prefill" and self._max_rows is not None and qo_host.numel() and int(qo_host[-1]) > self._max_rows:
            raise ValueError(
                f"the {int(qo_host[-1])} query rows of this plan exceed the {self._max_rows} rows the fixed launch was built " "for (max_total_num_rows)"
            )
        if qo_host.numel() and int(qo_host[0]) != 0:
            raise unsupported(
                CLASS,
                f"qo_indptr starting at {int(qo_host[0])}",
                "qo_indptr[0] == 0 (the packed query rows start at row 0)",
            )
        if kv_indptr_host.numel() and int(kv_indptr_host[-1]) >= 2**31:
            raise unsupported(
                CLASS,
                f"kv_indptr[-1] = {int(kv_indptr_host[-1])}",
                "page-table offsets below 2^31 (the kernels read them as int32)",
            )
        last_host = None
        max_page = -1
        if self.kind == "ragged":
            kv_lens = kv_spans.tolist()
        else:
            if kv_last_page_len is None or kv_indices is None:
                raise unsupported(
                    CLASS,
                    "a paged plan without kv_indices / kv_last_page_len",
                    "the paged KV CSR triple",
                )
            last_host = kv_last_page_len.to("cpu", non_blocking=False).to(torch.int64)
            if last_host.numel() != kv_spans.numel():
                raise unsupported(
                    CLASS,
                    f"kv_last_page_len of {last_host.numel()} entries for {kv_spans.numel()} requests",
                    "one last-page length per request",
                )
            if bool(((last_host < 0) | (last_host > page_size)).any()):
                raise unsupported(
                    CLASS,
                    "a kv_last_page_len outside 0..page_size",
                    f"last-page lengths in 0..{page_size}",
                )
            n_pages = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
            if kv_indices.numel() < n_pages:
                raise unsupported(
                    CLASS,
                    f"kv_indices of {kv_indices.numel()} entries for kv_indptr[-1] = {n_pages}",
                    "one page index per referenced page",
                )
            # a prefill fixed launch checks the page indices at its first plan only: later plans run before every replay and
            # a range check is a device readback
            unchecked = self.graph and self.kind == "prefill" and self._fixed is not None
            if n_pages and not unchecked:
                bounds = torch.aminmax(kv_indices[:n_pages])
                # only these two scalars cross from the device; one readback waits for both
                lo, hi = torch.stack([bounds.min.to(torch.int64), bounds.max.to(torch.int64)]).to("cpu", non_blocking=False).tolist()
                if lo < 0:
                    raise unsupported(CLASS, "a negative page index", "page indices in 0..num_pages-1")
                max_page = hi  # checked against the cache at run()
            # a request without pages has no keys, whatever its last-page entry (the planner's rule)
            kv_lens = torch.where(kv_spans > 0, (kv_spans - 1) * page_size + last_host, 0).tolist()
        q_lens = (qo_host[1:] - qo_host[:-1]).tolist()
        # the causal class places rows bottom-right; the other two need a key per request with query tokens
        positional = mask_mode == MASK_CAUSAL
        for i, (ql, kl) in enumerate(zip(q_lens, kv_lens, strict=True)):
            if ql < 0 or kl < 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with a decreasing qo_indptr / kv_indptr",
                    "non-decreasing offsets",
                )
            # a decode request without keys is a null request in either mask mode: no unit, its rows filled at run()
            if self.kind == "decode" and kl == 0:
                continue
            if positional and ql > kl:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over {kl} keys",
                    "kv_len >= q_len per request (the causal class)",
                )
            if not positional and ql > 0 and kl == 0:
                raise unsupported(
                    CLASS,
                    f"request {i} with {ql} query tokens over no key",
                    "at least one key per request with query tokens "
                    + ("(a custom mask selects among the request's keys)" if mask_mode == MASK_KEY_SET else "(a non-causal row sees its request's keys)"),
                )
        key_sets = None
        if masked:
            for name, t in (
                ("custom_mask", custom_mask),
                ("packed_custom_mask", packed_custom_mask),
            ):
                if t is not None and not isinstance(t, torch.Tensor):
                    raise unsupported(CLASS, f"{name} of type {type(t).__name__}", "a torch.Tensor")
        if self.graph and self.kind == "prefill":
            self._check_graph_mask(custom_mask, packed_custom_mask, q_lens, kv_lens)
        elif masked:
            # the rows' key sets in the kernels' layout, from a snapshot of the caller's mask (a later in-place change cannot reach
            # the plan); the window is ANDed into the sets here
            try:
                key_sets = engine.pack_key_sets(
                    q_lens,
                    kv_lens,
                    custom_mask if packed_custom_mask is None else None,
                    packed_custom_mask,
                    window_left,
                )
            except ValueError as e:
                raise unsupported(
                    CLASS,
                    str(e),
                    "a custom_mask of sum(q_len * kv_len) elements, or its bitorder='little' packed bytes",
                ) from None
        config = engine.default_config(D=D, kv_fmt=kv_fmt)
        if D in engine.Q2_DEFAULT_DIMS and self.kind != "decode" and g >= engine.Q2_DEFAULT_MIN_GROUP[D] and kv_fmt == "bf16":
            from dataclasses import replace

            from .swaps.operands import arch_smem_cap

            # the paired placement (two Q tiles per CTA, one per softmax warpgroup): same bits, faster prefill (paged and ragged) from GQA
            # group engine.Q2_DEFAULT_MIN_GROUP up (smaller groups keep the one-warpgroup body). Its two Q tiles and the
            # smem O_m leave room for a 4-slot K / V ring on 328 KB parts (SM107) and a 3-slot ring on 228 KB parts (SM100 / SM103) at
            # D = 64; at D = 128 the placement fits the 328 KB parts only (engine.Q2_RING)
            slots = engine.Q2_RING[D][arch_smem_cap(self.device) >= (300 << 10)]
            if slots:
                config = replace(config, softmax_wgs=2, q2=True, kv_slots=slots)
        if self.graph:
            # the fixed launch's tables and the page-table buffers are written in place. Under inference mode the writes are legal
            # for tensors created inside it (a plan built or first planned under torch.inference_mode()) and outside it alike,
            # so a plan may be built, planned and replanned on either side
            with torch.inference_mode():
                self._plan_fixed(
                    config,
                    qo_host,
                    kv_indptr_host,
                    last_host,
                    kv_indptr,
                    kv_indices,
                    kv_last_page_len,
                    num_qo_heads,
                    num_kv_heads,
                    D,
                    page_size,
                    int(window_left),
                    float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(D),
                    int(q_len_per_req),
                    non_blocking,
                    max_page,
                    qo_indptr,
                    has_sinks,
                    mask_mode=mask_mode,
                    key_mask=custom_mask if masked else None,
                    kv_fmt=kv_fmt,
                    kv_dtype=kv_dtype,
                    v_sf_swizzled=v_sf_swizzled,
                    cls=cls,
                )
            self._masked = masked
            return
        planned, config = self._plan_units(
            qo_host,
            kv_indptr_host,
            last_host,
            num_qo_heads,
            num_kv_heads,
            D,
            page_size,
            window_left,
            config,
            causal=mask_mode != MASK_NON_CAUSAL,
            key_sets=key_sets,
            has_sinks=has_sinks,
            kv_fmt=kv_fmt,
        )
        # the kernels read the page table on the device as int32 (CPU metadata is staged here) from snapshots: kv_indptr's is
        # the plan's own (engine.plan_attention: the descriptor table holds its offsets), kv_indices' is taken here; a later
        # in-place change by the caller cannot reach a plan built from the old values, and the plan is published only once
        # everything it runs with exists
        kv_indices_dev = (
            kv_indices.to(
                device=self.device,
                dtype=torch.int32,
                non_blocking=non_blocking,
                copy=True,
            ).contiguous()
            if kv_indices is not None
            else torch.zeros(1, dtype=torch.int32, device=self.device)
        )
        self._planned = planned
        self._config = config
        self._kv_indptr = planned.kv_indptr
        self._kv_indices = kv_indices_dev
        self._max_page = max_page
        self._total_kv = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
        self._sm_scale = float(sm_scale) if sm_scale is not None else 1.0 / math.sqrt(D)
        self._scale_log2 = _plan_scale_log2(self._sm_scale)
        self._window_left = int(window_left)
        self._causal = mask_mode != MASK_NON_CAUSAL
        self._total_q = int(qo_host[-1].item()) if qo_host.numel() else 0
        self._heads = (num_qo_heads, num_kv_heads, D)
        self._page = page_size
        self._masked = masked
        self._kv_fmt = kv_fmt
        self._kv_dtype = kv_dtype
        self._v_sf_swizzled = v_sf_swizzled
        self.CLASS = cls  # the planned class names the typed errors from here on

    def _check_graph_mask(
        self,
        custom_mask: Optional[torch.Tensor],
        packed_custom_mask: Optional[torch.Tensor],
        q_lens: list,
        kv_lens: list,
    ) -> None:
        """A paged prefill plan of a fixed launch against its mask buffer: the buffer decides, for the plan's lifetime,
        whether its plans bring a custom mask (the captured kernels are those of one mask mode)."""
        masked = custom_mask is not None or packed_custom_mask is not None
        if not masked:
            if self._mask_buffer is not None:
                raise unsupported(
                    CLASS,
                    "a plan without a custom mask on a fixed launch built with custom_mask_buffer",
                    "a custom mask at every plan (the buffer selects the explicit-key-set class for the plan's lifetime), "
                    "or a fixed launch built without custom_mask_buffer",
                )
            return
        if self._mask_buffer is None:
            raise unsupported(
                CLASS,
                "a custom mask on a fixed launch built without custom_mask_buffer",
                "a fixed launch built with custom_mask_buffer (the captured kernels read the key bits there)",
            )
        if packed_custom_mask is not None:
            raise unsupported(
                CLASS,
                "packed_custom_mask on a fixed launch",
                "the unpacked custom_mask (its bits are packed on the device at every plan)",
            )
        assert custom_mask is not None
        if custom_mask.device != self.device and custom_mask.device.type != "cpu":
            raise unsupported(
                CLASS,
                f"a custom_mask on {custom_mask.device}",
                f"a mask on the plan's device {self.device} or on the CPU",
            )
        want = sum(ql * kl for ql, kl in zip(q_lens, kv_lens, strict=True))
        if custom_mask.numel() != want:
            raise unsupported(
                CLASS,
                f"custom_mask: {custom_mask.numel()} elements; the batch's masks have sum(q_len * kv_len) = {want}",
                "a custom_mask of sum(q_len * kv_len) elements",
            )

    def _plan_units(
        self,
        qo_host: torch.Tensor,
        kv_indptr_host: torch.Tensor,
        last_host: Optional[torch.Tensor],
        num_qo_heads: int,
        num_kv_heads: int,
        D: int,
        page_size: int,
        window_left: int,
        config: engine.AttnConfig,
        *,
        causal: bool = True,
        key_sets: Optional[engine.KeySets] = None,
        has_sinks: Optional[bool] = None,
        kv_fmt: str = "bf16",
    ) -> Tuple[engine._Planned, engine.AttnConfig]:
        """The engine's plan in the plan's workspace, and the configuration it was built with. ``key_sets`` selects the
        ``key_set`` mode; without it the causal mode, or with ``causal=False`` the non-causal mode
        (``engine.plan_attention``). ``kv_fmt``: the planned KV cache format."""
        # the visibility data of the mode whose keys are data; the other two plans state nothing here
        visibility: Dict[str, Any] = {} if key_sets is None else {"key_sets": key_sets}
        # the bf16 class's plan reaches the engine with the bf16 class's arguments; a low-bit class adds its cache format
        fmt_kw: Dict[str, Any] = {} if kv_fmt == "bf16" else {"kv_fmt": kv_fmt}
        try:
            planned = engine.plan_attention(
                qo_host,
                kv_indptr_host,
                last_host,
                num_qo_heads,
                num_kv_heads,
                D,
                page_size,
                window_left,
                config,
                self.workspace,
                self.device,
                ragged=self.kind == "ragged",
                causal=causal,
                has_sinks=has_sinks,
                null_requests=self.kind == "decode",
                **visibility,
                **fmt_kw,
            )
        except engine.WorkspaceTooSmall as small:
            # the planner's split units need more partials space than the workspace holds. A plan-owned workspace grows to the
            # need and the split plan is made again; a caller's workspace is the caller's capacity: plan fused units instead
            # (every unit keeps all its chunks in one CTA; the same bits, R3 -- the split kind only buys parallelism), which
            # needs no partials at all
            from dataclasses import replace

            if self.grow_workspace:
                self.reset_workspace(torch.empty(small.needed, dtype=torch.uint8, device=self.device))
            else:
                config = replace(config, split_policy="fused")
            try:
                planned = engine.plan_attention(
                    qo_host,
                    kv_indptr_host,
                    last_host,
                    num_qo_heads,
                    num_kv_heads,
                    D,
                    page_size,
                    window_left,
                    config,
                    self.workspace,
                    self.device,
                    ragged=self.kind == "ragged",
                    causal=causal,
                    has_sinks=has_sinks,
                    null_requests=self.kind == "decode",
                    **visibility,
                    **fmt_kw,
                )
            except engine.WorkspaceTooSmall as e:
                raise unsupported(
                    CLASS,
                    f"a workspace of {self.workspace.numel() * self.workspace.element_size()} bytes",
                    f"at least {e.needed} bytes for this batch's split-KV partials",
                ) from None
        return planned, config

    def _plan_fixed(
        self,
        config: engine.AttnConfig,
        qo_host: torch.Tensor,
        kv_indptr_host: torch.Tensor,
        last_host: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_last_page_len: torch.Tensor,
        Hq: int,
        Hkv: int,
        D: int,
        page: int,
        window_left: int,
        sm_scale: float,
        q_len_per_req: int,
        non_blocking: bool,
        max_page: int,
        qo_indptr: Optional[torch.Tensor] = None,
        has_sinks: Optional[bool] = None,
        *,
        mask_mode: str,
        key_mask: Optional[torch.Tensor] = None,
        kv_fmt: str = "bf16",
        kv_dtype: torch.dtype = torch.bfloat16,
        v_sf_swizzled: bool = False,
        cls: str = CLASS,
    ) -> None:
        """The plan of a fixed launch: the first builds the launch, every one is written into its tables and the page-table
        buffers (``engine.FixedLaunch``), after the frozen options are checked. A prefill launch's kernel knobs (the paired
        placement, the ring) are those of the first plan; its row capacity is ``max_total_num_rows`` or, without it, the
        first plan's row count. ``kv_fmt`` (with its cache dtype and the planned
        class's name ``cls``) and ``v_sf_swizzled`` select the captured kernels like the mask mode and are frozen with it."""
        assert self._kv_buffers is not None
        indptr_buf, indices_buf, last_buf = self._kv_buffers
        c = _plan_scale_log2(sm_scale)
        # the mask mode is frozen with the rest: it selects the captured kernels (the body and the fixup of that class), as do
        # the KV cache format and the layout of an NVFP4 cache's V block scales
        frozen = (
            Hq,
            Hkv,
            D,
            page,
            window_left,
            # a per-tensor class forms its constant with k_scale at run(): its plan is identified by sm_scale itself
            sm_scale if _per_tensor(kv_fmt) else c,
            mask_mode,
            kv_fmt,
            bool(v_sf_swizzled),
        )
        if self._frozen_plan is not None and frozen != self._frozen_plan:
            names = (
                "num_qo_heads",
                "num_kv_heads",
                "head_dim",
                "page_size",
                "window_left",
                "sm_scale (its binary32 log2 scale)",
                "causal (the mask mode)",
                "kv_data_type / use_token_head_sf (the KV cache format)",
                "v_sf_swizzled",
            )
            changed = ", ".join(f"{n} {new} after {old}" for n, new, old in zip(names, frozen, self._frozen_plan, strict=True) if new != old)
            raise unsupported(
                cls,
                f"a replan of a fixed launch with {changed}",
                "the options of the launch's first plan (a captured graph holds them); only the KV lengths and the page " "table may change",
            )
        # the sinks declaration selects the captured kernels: the first one given is the launch's, and a plan without one
        # keeps it
        if has_sinks is not None:
            if self._has_sinks is not None and bool(has_sinks) != self._has_sinks:
                raise unsupported(
                    cls,
                    f"a replan of a fixed launch with has_sinks={has_sinks} after has_sinks={self._has_sinks}",
                    "the sinks declaration of the launch's first plan (a captured graph holds the kernels it selects)",
                )
            if self._frozen_run is not None and self._frozen_run[2] != bool(has_sinks):
                raise unsupported(
                    cls,
                    f"has_sinks={has_sinks} on a fixed launch whose first run() was " + ("with" if self._frozen_run[2] else "without") + " sinks",
                    "the presence of sinks of the launch's first run()",
                )
        total_q = int(qo_host[-1].item()) if qo_host.numel() else 0
        # the launch and the row capacity of a first plan become the plan's only once that plan has succeeded
        fixed, max_rows = self._fixed, self._max_rows
        if fixed is None:
            decode = self.kind == "decode"
            if not decode and max_rows is None:
                max_rows = total_q
            fixed = engine.FixedLaunch(
                qo_host.numel() - 1,
                q_len_per_req if decode else None,
                Hq,
                Hkv,
                D,
                page,
                config,
                self.workspace,
                self.device,
                max_rows=None if decode else max_rows,
                kv_indptr=indptr_buf,
                mask_mode=mask_mode,
                key_buffer=self._mask_buffer if key_mask is not None else None,
                kv_fmt=kv_fmt,
            )
        else:
            from dataclasses import replace

            # the kernel is the first plan's; the unit kind is this plan's
            config = replace(fixed.config, split_policy=config.split_policy)
        fmt_kw: Dict[str, Any] = {} if kv_fmt == "bf16" else {"kv_fmt": kv_fmt}
        planned = engine.plan_attention(
            qo_host,
            kv_indptr_host,
            last_host,
            Hq,
            Hkv,
            D,
            page,
            window_left,
            config,
            causal=mask_mode != MASK_NON_CAUSAL,
            fixed=fixed,
            non_blocking=non_blocking,
            has_sinks=self._has_sinks if has_sinks is None else bool(has_sinks),
            key_mask=key_mask,
            **fmt_kw,
        )
        # the captured kernels read the page table from the launch's buffers: refreshed here unless the caller's tensors are
        # those buffers
        for buf, src in (
            (indptr_buf, kv_indptr),
            (indices_buf, kv_indices),
            (last_buf, kv_last_page_len),
            (self._qo_buffer, qo_indptr),
        ):
            if buf is None:
                continue
            if src is None or (src.device == buf.device and src.data_ptr() == buf.data_ptr()):
                continue
            buf[: src.numel()].copy_(src, non_blocking=non_blocking)
        if has_sinks is not None:
            self._has_sinks = bool(has_sinks)
        self._fixed, self._max_rows = fixed, max_rows
        self._planned = planned
        self._config = config
        self._kv_indptr = indptr_buf
        self._kv_indices = indices_buf
        self._max_page = max_page
        self._total_kv = int(kv_indptr_host[-1]) if kv_indptr_host.numel() else 0
        self._sm_scale = sm_scale
        self._scale_log2 = c
        self._window_left = window_left
        self._causal = mask_mode != MASK_NON_CAUSAL
        self._total_q = total_q
        self._heads = (Hq, Hkv, D)
        self._page = page
        self._kv_fmt = kv_fmt
        self._kv_dtype = kv_dtype
        self._v_sf_swizzled = v_sf_swizzled
        self.CLASS = cls  # the planned class names the typed errors from here on
        self._frozen_plan = frozen

    # ------------------------------------------------------------------ run
    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        return_lse: bool,
        lse: Optional[torch.Tensor],
        sinks=None,
        kv_cache_sf=None,
        k_scale=None,
        v_scale=None,
        enable_pdl: Optional[bool] = None,
        lse_base: str = "log2",
        lse_layout: str = "NH",
    ):
        """Validate the run-time inputs once, then launch the plan. ``return_lse``: ``(out, lse)`` with the LSE member in
        ``lse_base`` (``"log2"`` | ``"ln"``) and ``lse_layout`` (``"NH"`` | ``"HN"``), written to ``lse`` when given (an
        ``lse`` buffer without ``return_lse`` is not used). ``sinks``: the fp32 ``(num_qo_heads,)`` per-head sink logits of the
        sink member. ``k_scale`` / ``v_scale``: the per-tensor scales of the low-bit classes, ``None`` or exactly ``1.0`` for
        the others; ``kv_cache_sf``: the scale tensors of the NVFP4-KV and token-head-scale classes."""
        if self._planned is None:
            raise RuntimeError("plan() must be called before run()")
        k_scale, v_scale = self._refuse_run_options(
            has_sinks=self._planned.has_sinks,
            return_lse=return_lse,
            lse_base=lse_base,
            lse_layout=lse_layout,
            k_scale=k_scale,
            v_scale=v_scale,
            sinks=sinks,
            kv_cache_sf=kv_cache_sf,
        )
        return self._launch(
            self._planned,
            q,
            k,
            v,
            out=out,
            return_lse=return_lse,
            lse=lse,
            lse_base=lse_base,
            lse_layout=lse_layout,
            sinks=sinks,
            window_left=self._window_left,
            kv_indptr=self._kv_indptr,
            config=self._config,
            enable_pdl=enable_pdl,
            kv_cache_sf=kv_cache_sf,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _refuse_run_options(
        self,
        *,
        has_sinks: Optional[bool],
        return_lse: bool,
        lse_base: str = "log2",
        lse_layout: str = "NH",
        k_scale=None,
        v_scale=None,
        sinks=None,
        kv_cache_sf=None,
    ) -> Tuple[float, float]:
        """The ``run()`` options outside the class: any of them set raises the typed error. ``has_sinks``: the plan's sinks
        declaration. Returns the per-tensor ``(k_scale, v_scale)`` as numbers (1.0 for a class without them)."""
        cls = self.CLASS
        if sinks is not None and self._masked:
            raise unsupported(
                CLASS,
                "sinks with a custom mask",
                "no sinks (the explicit-key-set class has no sink member)",
            )
        mismatch = engine.sinks_declaration_mismatch(has_sinks, sinks)
        if mismatch is not None:
            raise unsupported(
                cls,
                mismatch,
                "the same sinks choice at every run() of the plan (a new plan() changes the declaration)",
            )
        if return_lse:
            if lse_base not in LSE_BASES:
                raise unsupported(cls, f"lse_base {lse_base!r}", 'lse_base "log2" or "ln"')
            if lse_layout not in ("NH", "HN"):
                raise unsupported(cls, f"lse_layout {lse_layout!r}", 'lse_layout "NH" or "HN"')
        lowbit = self._kv_fmt != "bf16"
        th = self._kv_fmt in TH_KV_FMTS
        # K / V of a bf16 cache are unscaled: a scale of None or exactly 1.0 is that operand, any other value is refused; the
        # per-tensor low-bit KV classes take the K / V scales as operands; the token-head-scale classes have their scales per
        # key, so a per-tensor K / V scale is unit-only there too
        if not lowbit or th:
            scales.check_unit_scales(cls, {"k_scale": k_scale, "v_scale": v_scale})
        k_scale = self._scalar(k_scale, "k_scale", cls)
        v_scale = self._scalar(v_scale, "v_scale", cls)
        fp4 = self._kv_fmt == "nvfp4"
        if kv_cache_sf is not None and not (fp4 or th):
            raise unsupported(
                cls,
                "kv_cache_sf on a plan without scale tensors",
                "a bf16 KV cache, an fp8 KV cache with the per-tensor k_scale / v_scale, an fp8 KV cache planned with "
                "use_token_head_sf=True, or an NVFP4 cache (kv_data_type uint8)",
            )
        if th and (not isinstance(kv_cache_sf, (tuple, list)) or len(kv_cache_sf) != 2):
            raise unsupported(
                cls,
                "a use_token_head_sf plan without kv_cache_sf=(k_sf, v_sf)",
                "the (k_sf, v_sf) tuple of float32 per-(token, head) scales with the cache",
            )
        if fp4 and kv_cache_sf is None:
            raise unsupported(
                cls,
                "an NVFP4 KV cache without kv_cache_sf",
                "the (k_sf, v_sf) e4m3 block scales (one per 16 elements of the head dim) with the cache",
            )
        return k_scale, v_scale

    def _launch(
        self,
        planned: engine._Planned,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        out: Optional[torch.Tensor],
        return_lse: bool,
        lse: Optional[torch.Tensor],
        lse_base: str,
        lse_layout: str,
        sinks,
        window_left: int,
        kv_indptr: torch.Tensor,
        config: engine.AttnConfig,
        enable_pdl: Optional[bool],
        kv_cache_sf=None,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ):
        """Check ``run()``'s tensors against ``planned`` and launch it: ``out``, or ``(out, lse)`` with ``return_lse``.
        ``kv_cache_sf`` and the per-tensor ``k_scale`` / ``v_scale`` are the planned low-bit class's (``_refuse_run_options``
        has checked which of them the class takes)."""
        cls = self.CLASS
        lowbit = self._kv_fmt != "bf16"
        th = self._kv_fmt in TH_KV_FMTS
        fp4 = self._kv_fmt == "nvfp4"
        Hq, Hkv, D = self._heads
        # the caller's tensor: the kernels may run on a reshaped or packed copy of it
        q_source = q
        if q.dim() == 4:
            q = q.reshape(-1, q.shape[-2], q.shape[-1])
        if q.dim() != 3 or q.shape[1] != Hq or q.shape[2] != D:
            raise unsupported(CLASS, f"q of shape {tuple(q.shape)}", f"(total_q, {Hq}, {D})")
        if self.graph and self.kind == "prefill":
            # the captured launch is built over the caller's q / out of the capture: the plan's rows are its first rows
            if q.shape[0] < self._total_q:
                raise unsupported(
                    CLASS,
                    f"{q.shape[0]} query rows",
                    f"at least the planned {self._total_q}",
                )
        elif q.shape[0] != self._total_q:
            raise unsupported(CLASS, f"{q.shape[0]} query rows", f"the planned {self._total_q}")
        if fp4:  # a float4_e2m1fn_x2 cache is the same bytes
            k, v = (t.view(torch.uint8) if KV_DTYPES.get(t.dtype) == "nvfp4" else t for t in (k, v))
        if q.dtype != torch.bfloat16 or k.dtype != self._kv_dtype or v.dtype != self._kv_dtype:
            raise unsupported(
                cls,
                f"dtypes ({q.dtype}, {k.dtype}, {v.dtype})",
                f"bf16 q and the planned {self._kv_dtype} k and v",
            )
        W = D // 2 if fp4 else D  # the cache row: D elements, or D / 2 packed bytes
        if q.device != self.device or k.device != self.device or v.device != self.device:
            raise unsupported(
                CLASS,
                f"q / k / v on ({q.device}, {k.device}, {v.device})",
                f"tensors on the plan's device {self.device}",
            )
        # the planned page size and head count are what the descriptor table and the KV lengths were built for: a cache of
        # another geometry would be read as live keys with no error from the kernel
        nhd = self.kv_layout == "NHD"
        for name, t in (("k", k), ("v", v)):
            if self.kind == "ragged":
                ok = t.dim() == 3 and (tuple(t.shape[1:]) == (Hkv, W) if nhd else (t.shape[0] == Hkv and t.shape[2] == W))
                want = f"(total_kv, {Hkv}, {W})" if nhd else f"({Hkv}, total_kv, {W})"
                if ok and (t.shape[0] if nhd else t.shape[1]) < self._total_kv:
                    ok = False
                    want += f" with at least the planned {self._total_kv} tokens"
            else:
                inner = (self._page, Hkv, W) if nhd else (Hkv, self._page, W)
                ok = t.dim() == 4 and tuple(t.shape[1:]) == inner
                want = f"(num_pages, {', '.join(map(str, inner))})"
                if ok and t.shape[0] <= self._max_page:
                    ok = False
                    want += f" with more than {self._max_page} pages (the largest planned page index)"
            if ok and t.stride(-1) != 1:
                ok = False
                want += " with a unit stride along the head dim (the kernels are compiled for it)"
            if ok and (t.data_ptr() % 16 or any(s % (16 // t.element_size()) for s in t.stride()[:-1])):
                ok = False
                want += " 16-byte aligned (base address and outer strides: the TMA descriptors and the 16-byte loads)"
            if not ok:
                raise unsupported(
                    CLASS,
                    f"{name} of shape {tuple(t.shape)} (strides {tuple(t.stride())}) at run()",
                    f"the planned {self.kv_layout} geometry {want}",
                )
        if not q.is_contiguous():
            q = q.contiguous()
        if q.data_ptr() % 16:
            raise unsupported(
                CLASS,
                "a q whose base address is not 16-byte aligned",
                "a 16-byte-aligned q (the TMA descriptor's requirement)",
            )
        storage = engine.plan_storage(planned)
        if out is None:
            out = torch.empty_like(q)
        elif out.shape != q.shape or out.dtype != torch.bfloat16 or out.device != self.device or not out.is_contiguous() or out.data_ptr() % 16:
            raise unsupported(
                CLASS,
                f"out {tuple(out.shape)} {out.dtype} on {out.device}",
                f"a contiguous bf16 ({q.shape[0]}, {Hq}, {D}) output on {self.device}",
            )
        elif engine._output_overlaps_kv(out, k, v):
            raise unsupported(
                cls,
                "an output that aliases the KV cache",
                "an output byte span disjoint from the KV caches (CTAs store rows while others still read pages)",
            )
        elif engine._overlaps_any(out, storage):
            raise unsupported(
                cls,
                "an output that aliases the float workspace buffer",
                "an output byte span disjoint from the workspace (the launch stores its split-KV partials there)",
            )
        elif engine._overlaps_any(out, (self._kv_indices, *engine.plan_tables(planned))):
            raise unsupported(
                CLASS,
                "an output that aliases the plan's tables, the page-index table or the custom mask buffer",
                "an output byte span disjoint from them (CTAs store rows while others still read the tables and the key bits)",
            )
        k_sf = v_sf = None
        if fp4:
            k_sf, v_sf = self._block_scales(kv_cache_sf, k, v, D, cls)
            if engine._output_overlaps_kv(out, k_sf, v_sf):
                raise unsupported(
                    cls,
                    "an output that aliases the NVFP4 block scales",
                    "an output byte span disjoint from kv_cache_sf (CTAs store rows while others still read scales)",
                )
        if th:
            k_sf, v_sf = kv_cache_sf
            try:
                engine.check_token_head_scales(k_sf, v_sf, k, v, out)
            except ValueError as e:
                raise unsupported(
                    cls,
                    f"kv_cache_sf of this form ({e})",
                    "float32 (k_sf, v_sf) on the plan's device, each of its cache's shape minus the head dim, disjoint " "from out",
                ) from None
        if engine.scales_overlap_storage(storage, k_sf, v_sf):
            raise unsupported(
                cls,
                "kv_cache_sf that aliases the float workspace buffer",
                "scale tensors disjoint from the workspace (the launch stores its split-KV partials there while CTAs read " "the scales)",
            )
        c, vs = self._scale_log2, 1.0
        if lowbit and not th:
            # the fp8-KV chain: the key scale inside the one log2 constant (formed in double, rounded once), the value scale as the
            # epilogue's binary32 multiplier
            try:
                c = engine.check_sm_scale(self._sm_scale, k_scale)
                vs = engine.check_v_scale(v_scale)
            except ValueError as e:
                raise unsupported(
                    cls,
                    f"k_scale {k_scale} / v_scale {v_scale}",
                    "a positive k_scale within the binary32 range whose log2 scale with sm_scale is a normal binary32 number, "
                    f"and a finite v_scale that is nonzero in binary32 ({e})",
                ) from None
        lse_nh = None
        if return_lse:
            nh_shape = (q.shape[0], Hq)
            if lse is not None:
                shape = nh_shape if lse_layout == "NH" else nh_shape[::-1]
                # the page table a run reads is the plan's own copy (plan() snapshots kv_indptr and kv_indices)
                # and the scale tensors of a low-bit cache are operands the kernels read
                tables = (
                    self._kv_indices,
                    *engine.plan_tables(planned),
                    *(s for s in (k_sf, v_sf) if s is not None),
                )
                bad = engine.check_lse_buffer(
                    lse,
                    q,
                    out,
                    k,
                    v,
                    shape,
                    q_source=q_source,
                    storage=storage,
                    tables=tables,
                )
                if bad is not None:
                    raise unsupported(
                        cls,
                        f"an lse buffer {bad}",
                        f"a contiguous fp32 {shape} buffer on {self.device} that aliases neither q, out, the KV cache nor the float workspace buffer",
                    )
            # the kernels write the (total_q, Hq) rows; the HN layout is a copy of them
            lse_nh = lse if lse is not None and lse_layout == "NH" else torch.empty(nh_shape, dtype=torch.float32, device=self.device)
        if self.graph:
            asked = (
                bool(return_lse),
                (lse_base, lse_layout) if return_lse else None,
                sinks is not None,
            )
            if self._frozen_run is not None and asked != self._frozen_run:
                raise unsupported(
                    CLASS,
                    f"run() of a fixed launch with (return_lse, LSE base and layout, sinks given) = {asked} after " f"{self._frozen_run}",
                    "the LSE mode and the presence of sinks of the launch's first run() (they select the captured kernels)",
                )
            if lowbit and not th and self._frozen_scales is not None and (c, vs) != self._frozen_scales:
                # the kernels take the softmax constant (the key scale inside it) and the value scale as launch arguments: a
                # captured graph holds the values of its capture, and a replay cannot follow another scale
                raise unsupported(
                    cls,
                    f"run() of a fixed launch with k_scale {k_scale} / v_scale {v_scale} (the softmax "
                    f"constant and the value scale {(c, vs)}) after a first run() with {self._frozen_scales}",
                    "the k_scale / v_scale of the launch's first run(): they are launch constants of the captured kernels, "
                    "which a replay cannot change (build another plan for a cache with other per-tensor scales)",
                )
        if sinks is not None:
            # the HN layout's copy writes the caller's buffer after the launch
            written = (out, lse_nh, lse if return_lse else None, *storage)
            bad = engine.check_sinks(sinks, Hq, self.device, written)
            if bad is not None:
                raise unsupported(
                    cls,
                    f"sinks {bad}",
                    f"a contiguous fp32 ({Hq},) tensor of per-head sink logits on {self.device} that aliases neither out, lse nor the float workspace buffer",
                )
        # the bf16 class's launch reaches the engine with the bf16 class's arguments; a low-bit class adds its cache format,
        # its value scale and its scale tensors
        lowbit_kw = (
            dict(
                kv_fmt=self._kv_fmt,
                vs=vs,
                k_sf=k_sf,
                v_sf=v_sf,
                v_sf_swizzled=self._v_sf_swizzled,
            )
            if lowbit
            else {}
        )
        if self.graph and self._frozen_run is None:
            # frozen once every check has passed: a refused first run() leaves the plan as it was
            self._frozen_run = asked
        if self.graph and return_lse and lse_layout == "HN":
            # the captured copy below covers the caller's whole buffer, whatever the plan: the rows no kernel writes are
            # zeroed here at every replay, so the columns beyond the plan are zeros instead of an earlier plan's rows
            with torch.inference_mode():
                lse_nh.zero_()
        engine._run_attention_validated(
            planned,
            q,
            k,
            v,
            kv_indptr,
            self._kv_indices,
            c,
            window_left,
            self.kv_layout,
            out,
            config,
            ragged=self.kind == "ragged",
            enable_pdl=enable_pdl,
            lse=lse_nh,
            lse_mode=engine.LSE_MODES[lse_base] if return_lse else 0,
            sinks=sinks,
            **lowbit_kw,
        )
        if self.graph and lowbit and not th and self._frozen_scales is None and q.shape[0]:
            # the launch constants of the kernels a capture holds: frozen by the first launch that was issued (an empty
            # query issues none)
            self._frozen_scales = (c, vs)
        if not return_lse:
            return out
        if lse_layout == "NH":
            return out, lse_nh
        if lse is None:
            lse = torch.empty(nh_shape[::-1], dtype=torch.float32, device=self.device)
        with torch.inference_mode():  # the caller's buffer may be an inference tensor
            lse.copy_(lse_nh.t())
        return out, lse

    def _block_scales(self, kv_cache_sf, k, v, D: int, cls: str):
        """The NVFP4-KV class's ``kv_cache_sf`` in its accepted forms -- a ``(k_sf, v_sf)`` tuple of tensors of the cache's
        leading dimensions with ``D / 16`` scales per row, or one packed tensor with K and V scales on dim 1 (4-D for ragged,
        5-D for paged) -- as two byte tensors (e4m3 or uint8 storage)."""
        from .support import unpack_paged_kv_cache as _unpack_paged_kv_cache

        try:
            if self.kind == "ragged" and isinstance(kv_cache_sf, torch.Tensor):
                if kv_cache_sf.ndim != 4 or kv_cache_sf.size(1) != 2:
                    raise ValueError("expected a 4-D ragged scale tensor with K and V on dim 1")
                kv_cache_sf = kv_cache_sf.unbind(dim=1)
            if isinstance(kv_cache_sf, (tuple, list)) and len(kv_cache_sf) != 2:
                raise ValueError("two scale tensors")
            if self.kind == "ragged":
                k_sf, v_sf = kv_cache_sf
            else:
                k_sf, v_sf = _unpack_paged_kv_cache(
                    tuple(kv_cache_sf) if isinstance(kv_cache_sf, list) else kv_cache_sf,
                    self.kv_layout,
                )
        except (ValueError, KeyError, TypeError) as e:
            raise unsupported(
                cls,
                f"kv_cache_sf of this form ({e})",
                "a (k_sf, v_sf) tuple of block-scale tensors or a packed scale tensor with K and V on dim 1",
            ) from None
        out = []
        for name, sf, cache in (("k_sf", k_sf, k), ("v_sf", v_sf, v)):
            if not isinstance(sf, torch.Tensor) or sf.dtype not in (
                torch.float8_e4m3fn,
                torch.uint8,
            ):
                raise unsupported(
                    cls,
                    f"{name} of dtype {getattr(sf, 'dtype', type(sf).__name__)}",
                    "e4m3 (float8_e4m3fn or uint8 bytes) block scales",
                )
            if (
                sf.device != self.device
                or sf.dim() != cache.dim()
                or tuple(sf.shape[:-1]) != tuple(cache.shape[:-1])
                or sf.shape[-1] != D // _SF_BLOCK
                or sf.stride(-1) != 1
            ):
                raise unsupported(
                    cls,
                    f"{name} of shape {tuple(sf.shape)} (strides {tuple(sf.stride())}) on {sf.device} for a cache of shape " f"{tuple(cache.shape)}",
                    f"the cache's leading dimensions with {D // _SF_BLOCK} unit-stride block scales per row, on the plan's device",
                )
            out.append(sf.view(torch.uint8))
        return out[0], out[1]

    @staticmethod
    def _scalar(x, name: str, cls: str) -> float:
        """A per-tensor scale: None (1.0), a Python number, or a 1-element floating-point tensor (a device tensor is read back
        once per tensor version and must be known before a CUDA-graph capture: ``scales.resolve_scale``)."""
        return scales.scale_value(x, name, cls)
