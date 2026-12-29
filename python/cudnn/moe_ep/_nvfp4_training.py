# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-capacity Blackwell NVFP4 training with deterministic 256-route K splits."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields
from weakref import finalize

from cuda.bindings import driver as cuda
import torch
import torch.distributed as dist
import torch.nn.functional as F

from ._config import _required_padded_rows, MoeEpFc1WeightLayout
from ._math import positive_fp32
from ._nvfp4 import TileGemm, mma_operand
from ._types import (
    _alloc_training_bundle,
    MoeEpNvfp4BackwardWeights,
    MoeEpNvfp4ForwardWeights,
    MoeEpNvfp4FusedForwardWeights,
    MoeEpNativeWeightStorageMode,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingWgradOperands,
    MoeFormat,
)
from ._validation import _validate_named_buffers, validate_readonly_against_outputs, validate_training_input, validate_training_non_aliasing

TILE = 256
# Target an FP8 E4M3 block scale of 112 (= 448 / 4) to allow for
# up to 4x growth from the 16-point Random Hadamard Transform.
_AUTO_NORM_TARGET = 672.0  # 112.0 * 6.0 (FP4 max)
_AUTO_NORM_MIN = 2.0**-30
_AUTO_NORM_MAX = 2.0**30
_FORWARD_SCALES = ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha")
_ROUTE_ROW_FIELDS = ("route_slots", "fc1_preact", "fc1_a", "fc1_sfa", "saved_a", "saved_sfa")
_WGRAD_OUT_FIELDS = ("fc1_wgrad_a", "fc1_wgrad_sfa", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb")


def route_table(ids, first, experts, rows):
    """Map padded expert-local rows to original rank/token/slot, or -1 for padding."""
    keys, order = torch.sort(ids.flatten(), stable=True)
    boundaries = torch.searchsorted(keys, torch.arange(first, first + experts + 1, device=ids.device, dtype=ids.dtype))
    counts = boundaries.diff()
    ends = (((counts + TILE - 1) // TILE) * TILE).cumsum(0)
    row = torch.arange(rows, device=ids.device)
    expert = torch.searchsorted(ends, row, right=True).clamp_max(experts - 1)
    local = row - F.pad(ends, (1, 0))[expert]
    slot = order[(boundaries[expert] + local).clamp_max(order.numel() - 1)]
    return torch.where(local < counts[expert], slot, -1), counts, ends


class Nvfp4Training:
    weight_storage_mode = "contiguous"

    def __init__(self, resolved, device):
        from ._nvfp4_compat import require_nvfp4_cutedsl

        require_nvfp4_cutedsl("Blackwell NVFP4 MoE training", device)
        config = resolved.public_config
        self.path = config.data_path
        self._has_auto_norms = any(v is None for v in (self.path.x_wgrad_norm, self.path.dgu_norm, self.path.a_wgrad_norm, self.path.dy_norm))
        init_x = 1.0 if self.path.x_wgrad_norm is None else self.path.x_wgrad_norm
        init_dgu = 1.0 if self.path.dgu_norm is None else self.path.dgu_norm
        init_a = 1.0 if self.path.a_wgrad_norm is None else self.path.a_wgrad_norm
        init_dy = 1.0 if self.path.dy_norm is None else self.path.dy_norm
        wgrad_norms = (
            positive_fp32(init_dgu * init_x, "FC1 wgrad divisor"),
            positive_fp32(init_dy * init_a, "FC2 wgrad divisor"),
        )
        self.encoding_norms = (self.path.x_wgrad_norm, self.path.dgu_norm, self.path.a_wgrad_norm, self.path.dy_norm)
        self.topology = resolved.topology
        self.group = config.parallel.ep_group
        self.resolved = resolved
        self.device = device
        model = config.model
        self.h, self.i, self.k = h, i, k = model.hidden_size, model.intermediate_size, model.top_k
        self.max_tokens = t = config.parallel.max_tokens_per_rank
        if t is None or t <= 0:
            raise ValueError("NVFP4 preparation requires a positive max_tokens_per_rank")
        e = self.topology.experts_per_rank
        if self.topology.ep_size not in (1, 8):
            raise ValueError("NVFP4 training supports EP1 or one EP8 NVLink domain")
        if h % 32 or i % 32:
            raise ValueError("NVFP4 tensor-core operands require H and I divisible by 32")
        if self.path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_THEN_UP:
            raise ValueError("NVFP4 training expects logical gate-then-up weights (from_trtllm converts the 16-row physical interleave)")
        if self.path.output_format is not MoeFormat.BF16 or self.path.combine_format is not MoeFormat.BF16 or not self.path.apply_topk_in_fc1:
            raise ValueError("NVFP4 training requires BF16 output/combine and pre-FC2 routing")
        if config.training_weight_storage_mode is not MoeEpNativeWeightStorageMode.CONTIGUOUS or config.parallel.drop_on_overflow:
            raise ValueError("NVFP4 training requires contiguous experts and dense routing")
        raw = t * k * self.topology.ep_size
        needed = _required_padded_rows(raw, experts_per_rank=e, padding_block=TILE)
        self.rows = p = resolved.receive_capacity.physical_recv_pool_rows
        if p < needed or p % TILE:
            raise ValueError(f"NVFP4 physical_recv_pool_rows must cover {needed} rows in multiples of {TILE}")
        tiles = p // TILE
        u8, sf, f32 = torch.uint8, torch.float8_e4m3fn, torch.float32
        self.requirements = {}

        def spec(name, shape, dtype):
            stride = torch.empty(shape, device="meta").stride()
            self.requirements[name] = (shape, stride, dtype, 16)

        self.compact_fc1_a = bool(self.path.nvfp4_fused_forward)
        self.recompute_fc1 = bool(self.path.recompute_fc1)
        fc1_a_rows = t * self.topology.ep_size if self.compact_fc1_a else p
        spec("fc1_a", (fc1_a_rows, h // 2), u8)
        spec("fc1_sfa", (fc1_a_rows, h // 16), sf)
        if not self.recompute_fc1:
            spec("saved_a", (p, i // 2), u8)
            spec("saved_sfa", (p, i // 16), sf)
        for name, dim in (("fc1_wgrad_a", h), ("fc1_b", 2 * i), ("fc2_a", i), ("fc2_b", h)):
            spec(name, (tiles, dim, TILE // 2), u8)
        for name, dim in (("fc1_wgrad_sfa", h), ("fc1_sfb", 2 * i), ("fc2_sfa", i), ("fc2_sfb", h)):
            spec(name, (tiles, dim, TILE // 16), sf)
        spec("activation_norms", (e, 2), f32)
        spec("expert_offsets", (e,), torch.int64)
        spec("valid_route_counts", (e,), torch.int64)
        spec("wgrad_expert_offsets", (e,), torch.int64)
        spec("wgrad_valid_route_counts", (e,), torch.int64)
        spec("route_slots", (p,), torch.int64)
        if not self.recompute_fc1:
            spec("fc1_preact", (p, 2 * i), f32)
        spec("output", (t, h), torch.bfloat16)
        spec("grad_activation", (t, h), torch.bfloat16)
        spec("dprob", (t, k), f32)
        self.buffers = {
            name: torch.empty(self.requirements[name][0], device=device, dtype=self.requirements[name][2]) for name in ("output", "grad_activation")
        }
        # Enable bounded-group direct-return backward for all real MoE shapes
        # (including medium batches like 512/2048 tokens) while keeping tiny unit
        # tests on the scalar fallback path.
        expected_tiles = t * k // TILE + e // 2
        large_batch = t * k // e >= 128 and tiles >= 32
        self.bounded_groups = large_batch and i % 256 == 0
        self.fused_recomp_grouped = self.recompute_fc1 and self.bounded_groups
        self.fused_grouped_out = self.bounded_groups
        self._dummy_i64 = torch.empty((4,), dtype=torch.int64, device=device)
        self._dummy_u8 = torch.empty((4,), dtype=torch.uint8, device=device)
        self._inline_fallback_wgrad = None
        routes_per_rank = t * k
        long_return = routes_per_rank >= 262144 or (routes_per_rank >= 512 * TILE and routes_per_rank // e >= 16 * TILE)
        self.long_recv_overlap = self.bounded_groups and self.topology.ep_size == 8 and long_return and h >= 6144 and i >= 3072
        # A long EP8 batch amortizes direct peer stores from the FC1 epilogue.
        # Top-6 V4 has fewer routes than top-8 at the same context length.
        # At 512+ tiles, a dense expert (16+ tiles on average) amortizes
        # the 64-tile direct-store group; medium batches use 32-tile groups,
        # and compact batches (<= 48 expected tiles) use 16-tile groups so
        # DualPack.receive overlaps with dgrad across >= 2 groups.
        self.group_tiles = 64 if long_return else (16 if expected_tiles <= 48 else 32)
        if self.bounded_groups:
            # Expert padding adds roughly half a tile per local expert under
            # balanced routing. Under EP > 1, add a small variance margin so
            # straggler ranks still complete in a single window without tail WGrad.
            group = self.group_tiles
            ep_margin = max(8, e // 6) if self.topology.ep_size > 1 else 0
            self.window = min(1024, max(group, ((expected_tiles + ep_margin + group - 1) // group) * group))
            self.window_widths = (self.window, group) if self.window > group else (group,)
        else:
            self.window = 64 if large_batch else 32 if tiles >= 32 else min(16, tiles)
            self.window_widths = (self.window, *(n for n in (32, 16, 4, 1) if n < self.window))
        # Size GroupedWgrad operand storage to one outer window (instead of the
        # full worst-case EP receive pool). Balanced routing completes in a single
        # window using the fast DENSE WGrad path; skewed routing that exceeds one
        # window flushes and accumulates window-by-window with zero extra VRAM.
        self.wgrad_slot_tiles = self.window
        self.windowed_wgrad = self.bounded_groups and (self.window < tiles)
        comm_sms = 12 if self.long_recv_overlap else (4 if self.topology.ep_size > 1 else 0)
        self.gemms = {
            shape: TileGemm(*shape, device, communication_sms=comm_sms) for shape in sorted({(TILE, 2 * i, h), (TILE, h, i), (TILE, i, h), (TILE, h, 2 * i)})
        }

        direct_shapes = {(i, h), (h, 2 * i)}
        if h % 128 or i % 128:
            direct_shapes.update(((2 * i, h), (h, i)))
        for n, k_dim in sorted(direct_shapes):
            self.gemms[TILE, n, k_dim].prepare_dgrad(e, n, k_dim, device)
        # Keep FC1 recomputation on a dedicated TileGemm so W1 and W1^T never
        # share fallback_weights or expert_sf when H == 2 * I.
        self.recomp_fc1_gemm = None
        if self.recompute_fc1:
            self.recomp_fc1_gemm = TileGemm(TILE, 2 * i, h, device, communication_sms=comm_sms)
            self.recomp_fc1_gemm.prepare_dgrad(e, 2 * i, h, device)
        self.recomp_x_ptrs = torch.empty(2, dtype=torch.int64, device=device) if self.recompute_fc1 else None

        from ._nvfp4_wgrad import GroupedWgrad, WindowEnds

        self.group_ends = torch.zeros(e, dtype=torch.int32, device=device)
        if self.windowed_wgrad:
            self.window_ends_op = WindowEnds(e, device)
            self.window_ends = torch.zeros(e, dtype=torch.int32, device=device)
            self.slot_base = torch.zeros(1, dtype=torch.int64, device=device)
            self.repack_x_ptrs = torch.zeros(6, dtype=torch.int64, device=device)
            self.repack_a_ptrs = None if self.recompute_fc1 else torch.zeros(6, dtype=torch.int64, device=device)
            wgrad_rows = self.wgrad_slot_tiles * TILE
        else:
            self.window_ends_op = None
            self.window_ends = None
            self.slot_base = None
            self.repack_x_ptrs = None
            self.repack_a_ptrs = None
            wgrad_rows = p
        self.grouped = [
            GroupedWgrad(
                m,
                n,
                wgrad_rows,
                e,
                self.group_ends,
                device,
                t * k // e,
                norm,
                windowed=self.windowed_wgrad,
            )
            for (m, n), norm in zip(((2 * i, h), (h, i)), wgrad_norms)
        ]
        from ._nvfp4_pack import GatherSwizzleX, PackTile, RepackSaved, SwiGLUBackward, SwiGLUForward

        self.rng_state = torch.zeros(2, dtype=torch.int32, device=device)
        self.recomp_alpha = torch.ones(e, dtype=torch.float32, device=device)
        self.recomp_fc1_norm = torch.ones(e, dtype=torch.float32, device=device)
        self.recomp_bounds = torch.zeros(2, dtype=torch.int64, device=device)
        self.repack_x = RepackSaved(
            h,
            0,
            indirect_k=k if self.compact_fc1_a else 0,
            rht_wgrad=self.path.rht_wgrad,
            rht_sign_mask=self.path.rht_sign_mask,
            fused_grouped=True,
            indirect_ptrs=self.windowed_wgrad,
        )
        self.repack_a = (
            None
            if self.recompute_fc1
            else RepackSaved(
                i,
                1,
                mask_padding=self.compact_fc1_a,
                rht_wgrad=self.path.rht_wgrad,
                rht_sign_mask=self.path.rht_sign_mask,
                fused_grouped=True,
                indirect_ptrs=self.windowed_wgrad,
            )
        )
        self.tile_recomp_gather = GatherSwizzleX(h, TILE, device, indirect_k=k if self.compact_fc1_a else 0) if self.recompute_fc1 else None
        self.tile_recomp_pack_a = (
            PackTile(i, torch.float32, True, True, rht=self.path.rht_wgrad, rht_sign_mask=self.path.rht_sign_mask) if self.recompute_fc1 else None
        )
        self.tile_recomp_a_tmp = (
            (torch.empty((TILE, i // 2), dtype=torch.uint8, device=device), torch.empty((TILE, i // 16), dtype=torch.float8_e4m3fn, device=device))
            if self.recompute_fc1
            else None
        )
        # Preallocate scalar-fallback recompute scratch on the prepared plan so
        # RouteConditions.while_true child graph capture performs zero dynamic allocations.
        self.tile_recomp_alpha_e = torch.empty((1,), dtype=torch.float32, device=device) if self.recompute_fc1 else None
        self.tile_recomp_fc1_n_e = torch.empty((1,), dtype=torch.float32, device=device) if self.recompute_fc1 else None
        self.tile_recomp_pre = torch.empty((TILE, 2 * i), dtype=torch.float32, device=device) if self.recompute_fc1 else None
        self.tile_recomp_valid = torch.empty((TILE, 1), dtype=torch.bool, device=device) if self.recompute_fc1 else None
        self.tile_recomp_zero = torch.zeros((1,), dtype=torch.float32, device=device) if self.recompute_fc1 else None
        self.tile_recomp_weighted = torch.empty((TILE, i), dtype=torch.float32, device=device) if self.recompute_fc1 else None
        self.pack_x = PackTile(h, torch.bfloat16, False, False, forward=True)
        self.pack_a = PackTile(i, torch.float32, False, False, forward=True)
        self.activation_fwd = SwiGLUForward(i, self.path.gate_up_clamp, device)
        self.activation_bwd = SwiGLUBackward(i, self.path.gate_up_clamp, device)
        self.tile_starts = torch.arange(0, self.rows, TILE, device=device)
        self.tile_experts = torch.empty_like(self.tile_starts)

        self.pack_feature = {
            (dim, dt): PackTile(
                dim,
                dt,
                False,
                False,
                stochastic_rounding=self.path.stochastic_rounding,
                philox_key=0x27182818 if dt == torch.bfloat16 else 0x13579BDF,
            )
            for dim, dt in {(h, torch.bfloat16), (2 * i, torch.float32)}
        }
        self.pack_token = {
            (dim, dt, deq): PackTile(
                dim,
                dt,
                True,
                deq,
                stochastic_rounding=self.path.stochastic_rounding,
                rht=self.path.rht_wgrad,
                rht_sign_mask=self.path.rht_sign_mask,
                philox_key=0x31415926 if dt == torch.bfloat16 else 0x2468ACE0,
            )
            for dim, dt, deq in {(h, torch.bfloat16, False), (2 * i, torch.float32, False)}
        }
        self.norm_slots = {
            "x_wgrad": torch.tensor([init_x], dtype=torch.float32, device=device),
            "dgu": torch.tensor([init_dgu], dtype=torch.float32, device=device),
            "a_wgrad": torch.tensor([init_a], dtype=torch.float32, device=device),
            "dy": torch.tensor([init_dy], dtype=torch.float32, device=device),
        }
        self._auto_one = torch.ones((1,), dtype=torch.float32, device=device)
        self._auto_tmp = torch.empty((1,), dtype=torch.float32, device=device)
        self._dgu_w2_denom = _AUTO_NORM_TARGET * (h**0.5)
        self.feature_scratch = {
            dim: (torch.empty((TILE, dim // 2), dtype=torch.uint8, device=device), torch.empty((TILE, dim // 16), dtype=torch.float8_e4m3fn, device=device))
            for dim in (h, 2 * i)
        }
        from ._nvfp4_schedule import acquire_non_pool_stream, release_non_pool_stream

        self._weight_raw_stream, self.weight_stream = acquire_non_pool_stream(device)
        self._release_weight_stream = finalize(self, release_non_pool_stream, device, self._weight_raw_stream)
        self._release_weight_stream.atexit = False
        self._capture_raw_stream, self._capture_stream = acquire_non_pool_stream(device)
        self._release_capture_stream = finalize(self, release_non_pool_stream, device, self._capture_raw_stream)
        self._release_capture_stream.atexit = False
        self.weight_join = torch.cuda.Event()
        from ._nvfp4_peer import TileExchange

        self.exchange = TileExchange(self)
        self.fused = None
        if self.path.nvfp4_fused_forward:
            from ._nvfp4_fused import FusedForward

            self.fused = FusedForward(self)
            out_shape, out_stride, out_dtype, _ = self.requirements["output"]
            self.requirements["output"] = (out_shape, out_stride, out_dtype, self.fused.out_align)
            self.grouped_forward = None
        else:
            from ._nvfp4_forward import ExpertForward

            self.grouped_forward = ExpertForward(self) if h % 128 == 0 and i % 128 == 0 else None
        return_rows = 2 * TILE
        self.dx = torch.empty((return_rows, h), device=device, dtype=torch.float32)
        self.dp = torch.empty((return_rows, 1), device=device, dtype=torch.float32)

        # Process full windows and the final live tail with device-side
        # loop bounds. Both the graph size and the window scratch are bounded.
        from ._nvfp4_schedule import WindowRoutes, RouteConditions, WindowBindings

        self.conditions = RouteConditions(device)
        from ._nvfp4_batch import BackwardWindow

        fc1_tiler, fc1_cluster = TileGemm.select_dgrad_tiler(h, 2 * i, self.group_tiles, peer_store=True)
        self.direct_return = (
            self.bounded_groups
            and self.topology.ep_size == 8
            and h >= 1024
            and h % 128 == 0
            and h % (fc1_tiler[1] * fc1_cluster[1]) == 0
            and self.group_tiles * TILE <= t * k
        )
        if self.bounded_groups:
            batch_sizes = dict.fromkeys(self.window_widths, self.group_tiles)
            fallback = 1
            self.bounds = torch.empty(2, dtype=torch.int64, device=device)
            self.run_base, self.live_tiles = self.bounds.unbind()
        else:
            batch_sizes = {n: min(n // 2, 16 if large_batch else 8) for n in self.window_widths if n % 2 == 0}
            fallback = max(n for n in self.window_widths if n % 2)
            self.window_ids = torch.arange(self.window, device=device)
            self.window_index = torch.empty_like(self.window_ids)
            self.run_base = torch.empty((), dtype=torch.int64, device=device)
            self.live_tiles = torch.empty_like(self.run_base)
        self.window_experts = torch.empty(self.window, dtype=torch.int64, device=device)
        self.window_inputs = {}
        self.window_outputs = {}
        win_input_names = ("route_slots",) if self.recompute_fc1 else ("route_slots", "fc1_preact")
        for name in win_input_names:
            shape, _, dtype, _ = self.requirements[name]
            rows = TILE * (self.window if name == "route_slots" else fallback)
            self.window_inputs[name] = torch.empty((rows, *shape[1:]), device=device, dtype=dtype)
        win_output_names = ("fc1_b", "fc1_sfb", "fc2_b", "fc2_sfb", "fc2_a", "fc2_sfa") if self.recompute_fc1 else ("fc1_b", "fc1_sfb", "fc2_b", "fc2_sfb")
        for name in win_output_names:
            shape, _, dtype, _ = self.requirements[name]
            self.window_outputs[name] = torch.empty((fallback, *shape[1:]), device=device, dtype=dtype)

        self.read_window = WindowBindings(self.window_inputs, TILE, device, write=False)
        self.write_window = WindowBindings(self.window_outputs, 1, device, write=True)
        batches = {n: BackwardWindow(self, n) for n in sorted(set(batch_sizes.values()))}
        self.batches = {width: batches[n] for width, n in batch_sizes.items()}
        if self.bounded_groups:
            self.routes = WindowRoutes(self.read_window)
        self.dgrad_divisors = torch.ones(2, dtype=torch.float32, device=device)
        self._div_ok = torch.empty((), dtype=torch.bool, device=device)
        self._div_pos = torch.empty((), dtype=torch.bool, device=device)
        self.remaining_tiles = torch.empty_like(self.live_tiles)
        self.more_tiles = torch.empty((), dtype=torch.bool, device=device)
        self._always_true = torch.ones((), dtype=torch.bool, device=device)
        self._has_tail = torch.empty((), dtype=torch.bool, device=device)
        self._single_window = torch.empty((), dtype=torch.bool, device=device)
        # Eager uses the same device-side route count without a D2H read. The
        # prepared graphs bind caller-owned records through pointer tables.
        self.eager_graphs = OrderedDict()
        self.eager_wgrad_graphs = OrderedDict()
        self.eager_deferred_wgrad_graphs = OrderedDict()
        self._retired_graphs = []
        self._eager_graph_limit = 256
        self._eager_direct_weights_per_dw_limit = 8
        self._eager_direct_evictions = 0
        self._eager_dw_evictions = 0
        self._fixed_dw = None
        self._eager_banks = tuple(
            (self.gemms[TILE, n, kk].fallback_weights.view(torch.float4_e2m1fn_x2).permute(1, 2, 0), self.gemms[TILE, n, kk].expert_sf)
            for n, kk in ((h, 2 * i), (i, h))
        )
        self._recomp_bank = self.recomp_fc1_gemm.fallback_weights.view(torch.float4_e2m1fn_x2).permute(1, 2, 0) if self.recompute_fc1 else None
        self._recomp_sf = self.recomp_fc1_gemm.expert_sf if self.recompute_fc1 else None
        interleave_modes = ((False, True) if self.fused is not None else (False,)) if self.recompute_fc1 else (False,)
        self._capture_stream.wait_stream(torch.cuda.current_stream(device))
        # Pre-capture fallback non-inline eager graphs during prepare_training();
        # inline and direct-weight eager graphs are keyed by pointer tuples
        # (LRU-bounded) and captured before exchange.begin() so eager avoids
        # per-step weight copies while using the fast DENSE WGrad path.
        for overlap in (False, True):
            for fc1_interleaved in interleave_modes:
                self._capture_eager_graph(overlap, fc1_interleaved, "none", None, None)

    def _reap_retired_graphs(self):
        if not self._retired_graphs:
            return
        still_busy = []
        for graph, done_event in self._retired_graphs:
            if done_event.query():
                graph.reset()
            else:
                still_busy.append((graph, done_event))
        self._retired_graphs = still_busy

    def _retire_graph(self, entry):
        graph, done_event = entry
        self._reap_retired_graphs()
        if done_event.query():
            graph.reset()
        else:
            self._retired_graphs.append((graph, done_event))

    def _get_fixed_dw(self, dw1, dw2):
        """Check both copy-back targets and reuse staging across caller inference modes."""
        if not torch.is_inference_mode_enabled() and (dw1.is_inference() or dw2.is_inference()):
            raise RuntimeError("copying staged gradients into inference tensors requires inference mode")
        if self._fixed_dw is None:
            e = self.topology.experts_per_rank
            with torch.inference_mode(False):
                self._fixed_dw = (
                    torch.empty((e, 2 * self.i, self.h), dtype=torch.float32, device=self.device),
                    torch.empty((e, self.h, self.i), dtype=torch.float32, device=self.device),
                )
        return self._fixed_dw

    def _capture_eager_graph(
        self,
        overlap: bool,
        fc1_interleaved: bool,
        wgrad_mode: str,
        dw1,
        dw2,
        *,
        banks=None,
        fc1_fwd_bank=None,
        fc1_fwd_sf=None,
        weight_key=None,
    ):
        dw_key = (0, 0) if dw1 is None else (dw1.data_ptr(), dw2.data_ptr())
        key = (overlap, fc1_interleaved, wgrad_mode, dw_key[0], dw_key[1], weight_key)
        entry = self.eager_graphs.get(key)
        if entry is not None:
            self.eager_graphs.move_to_end(key)
            return entry
        self._reap_retired_graphs()
        graph = torch.cuda.CUDAGraph()
        done_event = torch.cuda.Event()
        cap_banks = self._eager_banks if banks is None else banks
        cap_recomp_bank = self._recomp_bank if fc1_fwd_bank is None else fc1_fwd_bank
        cap_recomp_sf = self._recomp_sf if fc1_fwd_sf is None else fc1_fwd_sf
        # torch.cuda.graph.__enter__ synchronizes the whole device. Explicit
        # thread-local capture preserves setup ordering without blocking unrelated threads.
        with torch.cuda.stream(self._capture_stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._live_windows(
                    cap_banks,
                    overlap,
                    fc1_fwd_bank=cap_recomp_bank,
                    fc1_fwd_sf=cap_recomp_sf,
                    fc1_interleaved=fc1_interleaved,
                    dw1=dw1,
                    dw2=dw2,
                    run_wgrad=wgrad_mode != "none",
                    accum_init=wgrad_mode == "accum",
                )
            finally:
                graph.capture_end()
        entry = (graph, done_event)
        self.eager_graphs[key] = entry
        fixed_dw_key = None if self._fixed_dw is None else (self._fixed_dw[0].data_ptr(), self._fixed_dw[1].data_ptr())
        if weight_key is not None and ((not self.windowed_wgrad) or (dw_key != (0, 0) and dw_key != fixed_dw_key)):
            same_dw_direct = [k for k in self.eager_graphs if k[:5] == key[:5] and k[5] is not None]
            while len(same_dw_direct) > self._eager_direct_weights_per_dw_limit:
                evict = same_dw_direct.pop(0)
                if evict[5] != weight_key:
                    self._eager_direct_evictions += 1
                self._retire_graph(self.eager_graphs.pop(evict))
        if wgrad_mode != "none" or weight_key is not None:
            dynamic_keys = [k for k in self.eager_graphs if k[2] != "none" or k[5] is not None]
            while len(dynamic_keys) > self._eager_graph_limit:
                evict = dynamic_keys.pop(0)
                if evict[5] is not None and evict[5] != weight_key:
                    self._eager_direct_evictions += 1
                # Changing weights alone can evict a main graph. Only the WGrad
                # caches measure pressure on gradient addresses independently.
                self._retire_graph(self.eager_graphs.pop(evict))
        return entry

    def _capture_eager_wgrad_graph(self, wgrad_mode: str, dw1, dw2):
        key = (wgrad_mode, dw1.data_ptr(), dw2.data_ptr())
        entry = self.eager_wgrad_graphs.get(key)
        if entry is not None:
            self.eager_wgrad_graphs.move_to_end(key)
            return entry
        self._reap_retired_graphs()
        graph = torch.cuda.CUDAGraph()
        done_event = torch.cuda.Event()
        with torch.cuda.stream(self._capture_stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                with self.conditions.if_true(self._single_window):
                    self._run_window_wgrad(dw1, dw2, accumulate=wgrad_mode == "accum")
            finally:
                graph.capture_end()
        entry = (graph, done_event)
        self.eager_wgrad_graphs[key] = entry
        while len(self.eager_wgrad_graphs) > self._eager_graph_limit:
            evict_key, old = self.eager_wgrad_graphs.popitem(last=False)
            if evict_key[1:3] != key[1:3]:
                self._eager_dw_evictions += 1
            self._retire_graph(old)
        return entry

    def _capture_eager_deferred_wgrad_graph(self, accumulate: bool, dw1, dw2):
        key = (bool(accumulate), dw1.data_ptr(), dw2.data_ptr())
        entry = self.eager_deferred_wgrad_graphs.get(key)
        if entry is not None:
            self.eager_deferred_wgrad_graphs.move_to_end(key)
            return entry
        self._reap_retired_graphs()
        graph = torch.cuda.CUDAGraph()
        done_event = torch.cuda.Event()
        with torch.cuda.stream(self._capture_stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                self._run_deferred_wgrad_loop(dw1, dw2, accumulate=accumulate)
            finally:
                graph.capture_end()
        entry = (graph, done_event)
        self.eager_deferred_wgrad_graphs[key] = entry
        while len(self.eager_deferred_wgrad_graphs) > self._eager_graph_limit:
            evict_key, old = self.eager_deferred_wgrad_graphs.popitem(last=False)
            if evict_key[1:3] != key[1:3]:
                self._eager_dw_evictions += 1
            self._retire_graph(old)
        return entry

    def _run_window_wgrad(self, dw1, dw2, *, accumulate: bool):
        self.grouped[1].run(dw2, None, None, self.tile_experts, self.window_ends, accumulate=accumulate, skip_a_bind=True)
        self.grouped[0].run(dw1, None, None, self.tile_experts, self.window_ends, accumulate=accumulate, skip_a_bind=True)

    def _bind_repack_ptrs(self, record, exec_out, write_public: bool):
        self.repack_x_ptrs[0].fill_(record.fc1_a.data_ptr())
        self.repack_x_ptrs[1].fill_(record.fc1_sfa.data_ptr())
        self.repack_x_ptrs[2].fill_(exec_out.fc1_wgrad_a.data_ptr() if write_public else 0)
        self.repack_x_ptrs[3].fill_(exec_out.fc1_wgrad_sfa.data_ptr() if write_public else 0)
        self.repack_x_ptrs[4].fill_(record.activation_norms.data_ptr())
        self.repack_x_ptrs[5].fill_(record.route_slots.data_ptr() if self.compact_fc1_a else 0)
        if self.repack_a_ptrs is not None:
            self.repack_a_ptrs[0].fill_(record.saved_a.data_ptr())
            self.repack_a_ptrs[1].fill_(record.saved_sfa.data_ptr())
            self.repack_a_ptrs[2].fill_(exec_out.fc2_a.data_ptr() if write_public else 0)
            self.repack_a_ptrs[3].fill_(exec_out.fc2_sfa.data_ptr() if write_public else 0)
            self.repack_a_ptrs[4].fill_(record.activation_norms.data_ptr())
            self.repack_a_ptrs[5].fill_(record.route_slots.data_ptr() if self.compact_fc1_a else 0)

    def close(self):
        with torch.cuda.device(self.device):
            for cache in (self.eager_graphs, self.eager_wgrad_graphs, self.eager_deferred_wgrad_graphs):
                for graph, done_event in cache.values():
                    if not done_event.query():
                        done_event.synchronize()
                    graph.reset()
                cache.clear()
            for graph, done_event in self._retired_graphs:
                if not done_event.query():
                    done_event.synchronize()
                graph.reset()
            self._retired_graphs.clear()
            self._inline_fallback_wgrad = None
            self._fixed_dw = None
            self._release_weight_stream()
            self._release_capture_stream()
            self.conditions.close()
            self.exchange.close()
            if self.fused is not None:
                self.fused.close()
                self.fused = None

    def _run_repack_window(self, cur, width: int, overlap: bool):
        repack_stream = self.weight_stream if overlap else cur
        if overlap:
            repack_stream.wait_stream(cur)
        with torch.cuda.stream(repack_stream):
            self.repack_x.run_window(
                self.repack_x_ptrs,
                self.tile_experts,
                self.norm_slots["x_wgrad"],
                self.live_tiles,
                self.slot_base,
                width,
                grouped_dst=self.grouped[0].b,
                ends=self.window_ends,
            )
            if not self.recompute_fc1:
                self.repack_a.run_window(
                    self.repack_a_ptrs,
                    self.tile_experts,
                    self.norm_slots["a_wgrad"],
                    self.live_tiles,
                    self.slot_base,
                    width,
                    grouped_dst=self.grouped[1].b,
                    ends=self.window_ends,
                )
        return repack_stream

    def _update_window_predicate(self, width):
        # Include a partial final group only when it has a live tile. Inline and deferred
        # WGrad must flush the same tile ranges so that their FP32 reductions round alike.
        threshold = width - self.group_tiles + 1 if self.bounded_groups else width
        torch.sub(self.live_tiles, self.run_base, out=self.remaining_tiles)
        torch.ge(self.remaining_tiles, threshold, out=self.more_tiles)

    def _live_windows(
        self,
        banks,
        overlap,
        *,
        fc1_fwd_bank=None,
        fc1_fwd_sf=None,
        fc1_interleaved=False,
        dw1=None,
        dw2=None,
        run_wgrad=False,
        accum_init=False,
    ):
        record = MoeEpTrainingForwardOutputs(**self.window_inputs)
        out = MoeEpTrainingBackwardOutputs(**self.window_outputs, grad_activation=self.buffers["grad_activation"])
        self.run_base.zero_()
        if self.windowed_wgrad:
            first_w = self.window_widths[0]
            torch.gt(self.live_tiles, first_w, out=self._has_tail)
            torch.logical_not(self._has_tail, out=self._single_window)
            # Peel Window 0 inside an IF child graph so side streams (reader/writer/worker)
            # exit capture cleanly before any subsequent IF/WHILE child graphs reuse them.
            # When live_tiles <= first_w (100% of balanced routing), Window 0 leaves all live
            # operands in self.grouped and the caller launches a single fast WGrad on worker
            # overlapping exchange.finish().
            with self.conditions.if_true(self._always_true):
                cur = torch.cuda.current_stream()
                self.window_ends_op.run(self.group_ends, self.bounds, 0, first_w, self.slot_base, self.window_ends)
                repack_stream = self._run_repack_window(cur, first_w, overlap)
                self.routes.fn(
                    self.read_window.external,
                    self.tile_experts,
                    self.bounds,
                    record.route_slots,
                    self.window_experts,
                    first_w,
                    cuda.CUstream(cur.cuda_stream),
                )
                self.batches[first_w].run(
                    self,
                    record,
                    self.dgrad_divisors,
                    banks,
                    overlap,
                    self.window_experts,
                    first_w,
                    fc1_fwd_bank=fc1_fwd_bank,
                    fc1_fwd_sf=fc1_fwd_sf,
                    fc1_interleaved=fc1_interleaved,
                )
                if overlap:
                    cur.wait_stream(repack_stream)
                self.run_base.add_(first_w)
            if run_wgrad:
                # Skewed routing (live_tiles > first_w): flush Window 0 before tail windows
                # reuse the single-window GroupedOperand buffers. Skipped on balanced routing.
                with self.conditions.if_true(self._has_tail):
                    self._run_window_wgrad(dw1, dw2, accumulate=accum_init)
        for n in self.window_widths:
            self._update_window_predicate(n)
            with self.conditions.while_true(self.more_tiles) as update_condition:
                cur = torch.cuda.current_stream()
                repack_stream = None
                if self.windowed_wgrad:
                    self.window_ends_op.run(self.group_ends, self.bounds, 0, n, self.slot_base, self.window_ends)
                    repack_stream = self._run_repack_window(cur, n, overlap)
                if self.bounded_groups:
                    self.routes.fn(
                        self.read_window.external,
                        self.tile_experts,
                        self.bounds,
                        record.route_slots,
                        self.window_experts,
                        n,
                        cuda.CUstream(cur.cuda_stream),
                    )
                else:
                    self.read_window.copy(self.run_base, n, fields=1 if (n in self.batches or self.recompute_fc1) else None)
                    torch.add(self.window_ids[:n], self.run_base, out=self.window_index[:n])
                    torch.index_select(self.tile_experts, 0, self.window_index[:n], out=self.window_experts[:n])
                if self.recompute_fc1 and not self.bounded_groups:
                    self.recomp_bounds[0].copy_(self.run_base)
                    self.recomp_bounds[1].copy_(self.live_tiles)
                if n in self.batches:
                    self.batches[n].run(
                        self,
                        record,
                        self.dgrad_divisors,
                        banks,
                        overlap,
                        self.window_experts,
                        n,
                        fc1_fwd_bank=fc1_fwd_bank,
                        fc1_fwd_sf=fc1_fwd_sf,
                        fc1_interleaved=fc1_interleaved,
                    )
                else:
                    self._tile_run(
                        record,
                        out,
                        self.dgrad_divisors,
                        banks,
                        overlap,
                        n,
                        self.window_experts,
                        fc1_fwd_bank=fc1_fwd_bank,
                        fc1_fwd_sf=fc1_fwd_sf,
                        fc1_interleaved=fc1_interleaved,
                    )
                    self.write_window.copy(self.run_base, n)
                if repack_stream is not None and overlap:
                    cur.wait_stream(repack_stream)
                if self.windowed_wgrad and run_wgrad:
                    self._run_window_wgrad(dw1, dw2, accumulate=True)
                self.run_base.add_(n)
                self._update_window_predicate(n)
                update_condition()

    def public_requirements(self):
        return dict(self.requirements)

    def public_symmetric_buffers(self):
        return {**self.buffers, "backward_input": self.exchange.dy, "dprob": self.exchange.dp}

    def alloc_backward_outputs(self, *, inline_wgrad: bool = False) -> MoeEpTrainingBackwardOutputs:
        requirements = self.requirements
        if inline_wgrad:
            requirements = {name: requirements[name] for name in ("grad_activation", "dprob")}
        return _alloc_training_bundle(MoeEpTrainingBackwardOutputs, requirements, self.device)

    def validate_bundle(self, bundle, cls, *, retained=False, inline_wgrad=False):
        if not isinstance(bundle, cls):
            raise TypeError(f"expected {cls.__name__}")
        items = {f.name: getattr(bundle, f.name) for f in fields(cls)}
        if cls is MoeEpTrainingForwardOutputs and self.recompute_fc1:
            for skipped in ("fc1_preact", "saved_a", "saved_sfa"):
                if items[skipped] is not None:
                    raise ValueError(f"out.{skipped} must be None when recompute_fc1=True")
                del items[skipped]
        if cls is MoeEpTrainingBackwardOutputs:
            if (bundle.wgrad_expert_offsets is None) != (bundle.wgrad_valid_route_counts is None):
                raise ValueError("supply both NVFP4 wgrad metadata buffers")
            missing_wgrad = [name for name in _WGRAD_OUT_FIELDS if items[name] is None]
            if missing_wgrad:
                if len(missing_wgrad) != len(_WGRAD_OUT_FIELDS):
                    raise ValueError("supply either all NVFP4 WGrad operand buffers on out or omit all of them for inline WGrad")
                if not inline_wgrad:
                    raise ValueError("omitting NVFP4 WGrad operand buffers on out requires inline WGrad (pass dw1 and dw2)")
                if bundle.wgrad_expert_offsets is not None:
                    raise ValueError("NVFP4 wgrad metadata buffers require WGrad operand buffers on out")
                for name in _WGRAD_OUT_FIELDS:
                    del items[name]
            if bundle.wgrad_expert_offsets is None:
                del items["wgrad_expert_offsets"], items["wgrad_valid_route_counts"]
        requirements = {name: self.requirements[name] for name in items}
        if retained and isinstance(bundle.route_slots, torch.Tensor):
            rows = bundle.route_slots.numel()
            if rows < TILE or rows > self.rows or rows % TILE:
                raise ValueError("retained NVFP4 record capacity must be a positive number of whole route tiles within the plan capacity")
            if rows < self.rows:
                for name in _ROUTE_ROW_FIELDS:
                    if name not in requirements or (self.compact_fc1_a and name in ("fc1_a", "fc1_sfa")):
                        continue
                    shape, stride, dtype, align = requirements[name]
                    requirements[name] = ((rows, *shape[1:]), stride, dtype, align)
        _validate_named_buffers(items, requirements, device=self.device)
        return items

    @torch.no_grad()
    def compact_record(self, record):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("compact_training_record reads the live row count and allocates outside CUDA Graph capture")
        items = self.validate_bundle(record, MoeEpTrainingForwardOutputs)
        live = int(record.expert_offsets[-1].item())
        if not 0 <= live <= self.rows or live % TILE:
            raise ValueError("invalid padded expert end in NVFP4 forward record")
        # Keep a valid device address for kernel arguments on an empty expert
        # rank. The device bounds exclude this dummy tile.
        rows = max(TILE, live)
        compact_fields = tuple(n for n in _ROUTE_ROW_FIELDS if not (self.compact_fc1_a and n in ("fc1_a", "fc1_sfa")))
        return MoeEpTrainingForwardOutputs(
            **{name: (None if value is None else (value[:rows] if name in compact_fields else value).clone()) for name, value in items.items()}
        )

    def validate_inputs(self, value, ids, prob):
        if not isinstance(value, torch.Tensor) or value.dtype != torch.bfloat16:
            raise TypeError("NVFP4 training inputs must be BF16 tensors")
        return validate_training_input(
            self.resolved,
            "activation or grad_output",
            value,
            ids,
            prob,
            device=self.device,
            validate_expert_ids=self.resolved.public_config.validation_mode == "strict",
        )

    def check_weight(self, weights, backward):
        e, h, i = self.topology.experts_per_rank, self.h, self.i
        if not backward and isinstance(weights, MoeEpNvfp4FusedForwardWeights):
            if self.fused is None:
                raise TypeError("MoeEpNvfp4FusedForwardWeights requires nvfp4_fused_forward=True")
            if weights.fc1_weight.shape != (e, 2 * i, h // 2) or weights.fc2_weight.shape != (e, h, i // 2) or weights.fc1_weight.device != self.device:
                raise ValueError(f"TRT-native NVFP4 weights do not match prepared plan ({e} experts, H={h}, I={i}, {self.device})")
            items = dict(
                payload0=weights.fc1_weight,
                sf0=weights.fc1_weight_sf,
                payload1=weights.fc2_weight,
                sf1=weights.fc2_weight_sf,
            )
            for name in _FORWARD_SCALES:
                t = getattr(weights, name)
                if t.device != self.device or t.dtype != torch.float32 or (t.numel() != 1 if name == "input_norm" else t.shape != (e,)):
                    raise ValueError(f"invalid FP32 checkpoint scale {name} for {e} experts")
            return items
        cls = MoeEpNvfp4BackwardWeights if backward else MoeEpNvfp4ForwardWeights
        if not isinstance(weights, cls):
            raise TypeError(f"expected {cls.__name__}")
        matrices = (
            ((weights.w1_transpose, (e, h, 2 * i)), (weights.w2_transpose, (e, i, h))) if backward else ((weights.fc1, (e, 2 * i, h)), (weights.fc2, (e, h, i)))
        )
        items = {}
        for idx, (matrix, shape) in enumerate(matrices):
            if matrix.format is not MoeFormat.NVFP4 or matrix.axis != 2 or matrix.shape != shape or matrix.device != self.device:
                raise ValueError(f"NVFP4 expert weights do not match prepared plan (expected K-packed shape {shape} on {self.device})")
            items[f"payload{idx}"], items[f"sf{idx}"] = matrix.data, matrix.scale
        if backward:
            for name in ("w1_norm", "w2_norm"):
                value = getattr(weights, name)
                if isinstance(value, torch.Tensor):
                    items[f"weights.{name}"] = value
        else:
            for name in _FORWARD_SCALES:
                t = getattr(weights, name)
                if t.device != self.device or t.dtype != torch.float32 or (t.numel() != 1 if name == "input_norm" else t.shape != (e,)):
                    raise ValueError(f"invalid FP32 checkpoint scale {name} for {e} experts")
        return items

    def gather(self, tensor, fill=0):
        padded = F.pad(tensor, (0, 0, 0, self.max_tokens - tensor.shape[0]), value=fill)
        if self.topology.ep_size == 1:
            return padded
        result = padded.new_empty((self.max_tokens * self.topology.ep_size, padded.shape[1]))
        dist.all_gather_into_tensor(result, padded, group=self.group)
        return result

    def tiles(self, ends):
        experts = torch.searchsorted(ends, self.tile_starts, right=True, out=self.tile_experts)
        experts.clamp_max_(self.topology.experts_per_rank - 1)
        for tile in range(self.rows // TILE):
            yield tile, slice(tile * TILE, (tile + 1) * TILE), experts[tile : tile + 1]

    def combine(self, routes, slots, dest, count, reduce_slots=True):
        global_tokens = self.max_tokens * self.topology.ep_size
        sentinel = global_tokens * self.k
        row = torch.arange(self.rows, device=slots.device)
        # Valid routes own distinct slots. Give each padding writer a private
        # index as well, so scatter never writes one address from multiple lanes.
        index = torch.where(slots >= 0, slots, sentinel + row)
        inverse = torch.full((sentinel + self.rows,), self.rows, dtype=torch.long, device=slots.device)
        inverse.scatter_(0, index, row)
        values = F.pad(routes, (0, 0, 0, 1)).index_select(0, inverse[:sentinel]).view(global_tokens, self.k, -1)
        if self.topology.ep_size != 1:
            dist.all_reduce(values, group=self.group)
        begin = self.topology.ep_rank * self.max_tokens
        local = values[begin : begin + count]
        if reduce_slots:
            result = local[:, 0].float()
            for slot in range(1, self.k):
                result = result + local[:, slot].float()
        else:
            result = local.squeeze(-1)
        dest[:count].copy_(result)
        return dest[:count]

    @torch.no_grad()
    def forward(self, x, ids, prob, weights, out):
        count = self.validate_inputs(x, ids, prob)
        writable = self.validate_bundle(out, MoeEpTrainingForwardOutputs)
        weight_tensors = self.check_weight(weights, False)
        validate_training_non_aliasing(dict(writable, x=x, ids=ids, prob=prob, **weight_tensors))
        validate_readonly_against_outputs({name: getattr(weights, name) for name in _FORWARD_SCALES}, writable)
        if self.fused is not None:
            return self.fused.forward(self, x, ids, prob, weights, out)
        ids = self.gather(ids, self.resolved.public_config.model.num_experts)
        slots, counts, ends = route_table(ids, self.topology.ep_rank * self.topology.experts_per_rank, self.topology.experts_per_rank, self.rows)
        out.route_slots.copy_(slots)
        out.valid_route_counts.copy_(counts)
        out.expert_offsets.copy_(ends)
        out.activation_norms[:, 0].copy_(weights.input_norm.reshape(()))
        out.activation_norms[:, 1].copy_(weights.fc1_norm_const)
        if self.grouped_forward is not None:
            return self.grouped_forward.run(self.exchange, x, prob, weights, out)
        x, prob = self.gather(x), self.gather(prob).flatten()
        routes = x.new_empty((self.rows, self.h))
        fc1, fc2 = self.gemms[TILE, 2 * self.i, self.h], self.gemms[TILE, self.h, self.i]
        bank1, bank2 = fc1.bind_dgrad(weights.fc1), fc2.bind_dgrad(weights.fc2)
        input_norm = weights.input_norm.resolve_neg()
        for _, rows, e in self.tiles(ends):
            slot = slots[rows]
            ix = slot.clamp_min(0)
            xt = torch.where(slot[:, None] >= 0, x[ix // self.k], 0)
            xp = out.fc1_a[rows], out.fc1_sfa[rows]
            self.pack_x.run(xt, input_norm, *xp)
            pre = fc1.dgrad(xp, bank1, e) * weights.fc31_alpha.index_select(0, e)
            out.fc1_preact[rows].copy_(pre)
            weighted = self.activation_fwd.run(pre, torch.where(slot >= 0, prob[ix], 0.0))
            ap = out.saved_a[rows], out.saved_sfa[rows]
            self.pack_a.run(weighted, weights.fc1_norm_const.index_select(0, e), *ap)
            routes[rows].copy_(fc2.dgrad(ap, bank2, e) * weights.fc2_alpha.index_select(0, e))
        return self.combine(routes, slots, out.output, count)

    def _bind_recomp_fc1(self, forward_weights, *, fixed_address: bool):
        if isinstance(forward_weights, MoeEpNvfp4FusedForwardWeights):
            e = self.topology.experts_per_rank
            fc1_g = self.recomp_fc1_gemm
            w_t = forward_weights.fc1_weight
            sf_t = forward_weights.fc1_weight_sf
            if not fixed_address and w_t.is_contiguous() and w_t.data_ptr() % 16 == 0 and sf_t.is_contiguous() and sf_t.data_ptr() % 16 == 0:
                # Zero-copy TRT-native weight consumption: fc1_weight is 16-byte
                # aligned (16-row gate/up interleaved) and fc1_weight_sf is already
                # F8_128x4 swizzled.
                bank = w_t.view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
                sf = sf_t.view(torch.float8_e4m3fn).view(fc1_g.expert_sf.shape)
                return bank, sf, forward_weights.fc31_alpha, True
            fc1_g.fallback_weights.copy_(w_t.view(torch.uint8))
            fc1_g.expert_sf.view(torch.uint8).reshape(e, -1).copy_(sf_t.view(torch.uint8))
            bank = fc1_g.fallback_weights.view(torch.float4_e2m1fn_x2).permute(1, 2, 0)
            return bank, fc1_g.expert_sf, forward_weights.fc31_alpha, True
        if isinstance(forward_weights, MoeEpNvfp4ForwardWeights):
            fc1_g = self.recomp_fc1_gemm
            bank, sf = fc1_g.bind_dgrad(forward_weights.fc1, fixed_address=fixed_address)
            return bank, sf, forward_weights.fc31_alpha, False
        raise TypeError("recompute_fc1=True requires forward_weights (MoeEpNvfp4ForwardWeights or MoeEpNvfp4FusedForwardWeights)")

    @torch.no_grad()
    def backward(
        self,
        dy,
        ids,
        prob,
        weights,
        record,
        out,
        overlap,
        dw1,
        dw2,
        *,
        accumulate_wgrad: bool = False,
        rng_seed: int = 0,
        rng_offset: int = 0,
        forward_weights=None,
    ):
        count = self.validate_inputs(dy, ids, prob)
        if (dw1 is None) != (dw2 is None):
            raise ValueError("supply both master gradient buffers")
        if accumulate_wgrad and dw1 is None:
            raise ValueError("accumulate_wgrad=True requires dw1 and dw2")
        for rng_name, rng_val in (("rng_seed", rng_seed), ("rng_offset", rng_offset)):
            if isinstance(rng_val, bool) or not isinstance(rng_val, int) or not (0 <= rng_val <= 0x7FFFFFFF):
                raise ValueError(f"{rng_name} must be an integer in [0, 2**31 - 1]; got {rng_val!r}")
        saved = self.validate_bundle(record, MoeEpTrainingForwardOutputs, retained=True)
        if out is None:
            out_targets = {}
            inline_only = dw1 is not None
        else:
            out_targets = self.validate_bundle(out, MoeEpTrainingBackwardOutputs, inline_wgrad=dw1 is not None)
            inline_only = out.fc1_b is None
        capturing = torch.cuda.is_current_stream_capturing()
        if inline_only and not self.fused_grouped_out and self._inline_fallback_wgrad is None and capturing:
            raise RuntimeError("warm up minimal inline-WGrad backward once before CUDA Graph capture on scalar-fallback shapes")
        weight_tensors = self.check_weight(weights, True)
        w1_norm_t = isinstance(weights.w1_norm, torch.Tensor)
        w2_norm_t = isinstance(weights.w2_norm, torch.Tensor)
        divisor1 = None if (w1_norm_t or self.path.dgu_norm is None) else positive_fp32(self.path.dgu_norm * weights.w1_norm, "FC1 dgrad divisor")
        divisor2 = None if (w2_norm_t or self.path.dy_norm is None) else positive_fp32(self.path.dy_norm * weights.w2_norm, "FC2 dgrad divisor")
        if self.recompute_fc1 and forward_weights is None:
            raise ValueError("recompute_fc1=True requires forward_weights to be passed to training_backward")
        if dw1 is not None:
            self.check_gradients(dw1, dw2)
            out_targets["dw1"] = dw1
            out_targets["dw2"] = dw2
        validate_training_non_aliasing(out_targets)
        validate_training_non_aliasing(saved)
        # Read-only inputs (including dy aliasing saved record.output, e.g. y.backward(y.detach()))
        # may overlap each other, but must never overlap any writable backward output or wgrad target.
        readonly_inputs = dict(saved, dy=dy, ids=ids, prob=prob, **weight_tensors)
        validate_readonly_against_outputs(readonly_inputs, out_targets)
        if self.recompute_fc1:
            fw_tensors = self.check_weight(forward_weights, False)
            validate_readonly_against_outputs(dict(fw_tensors, fc31_alpha=forward_weights.fc31_alpha), out_targets)
        if dw1 is not None and accumulate_wgrad:
            for g_op in self.grouped:
                g_op.prepare_accumulate()
        # Fresh buffers cannot overlap live inputs. Reject all caller-owned
        # aliases and capture warmup guards before allocating even the minimal inline bundle.
        if out is None:
            out = self.alloc_backward_outputs(inline_wgrad=inline_only)
        if record.route_slots.numel() < self.rows:
            torch.le(record.expert_offsets[-1], record.route_slots.numel(), out=self.more_tiles)
            torch._assert_async(self.more_tiles, "NVFP4 expert offsets exceed retained record capacity")
        if self.path.stochastic_rounding:
            self.rng_state[0].fill_(rng_seed)
            self.rng_state[1].fill_(rng_offset)
        main = torch.cuda.current_stream()
        worker = self.weight_stream if overlap else main
        exchange = self.exchange
        # In eager mode, bind caller weight addresses zero-copy (keying the LRU eager
        # graph cache on weight pointers) unless repeated evictions indicate a caller
        # allocating fresh weight buffers every step, or sync-debug mode forbids a new
        # capture on a cache miss (in which case use the pre-captured fallback graph).
        wgrad_mode = "none" if (not self.windowed_wgrad or dw1 is None) else ("accum" if accumulate_wgrad else "overwrite")
        use_fixed_weights = (not capturing) and (self._eager_direct_evictions >= 4)
        use_fixed_dw = (not capturing) and (wgrad_mode != "none") and (self._eager_dw_evictions >= 4)
        graph_dw1, graph_dw2 = self._get_fixed_dw(dw1, dw2) if use_fixed_dw else (dw1, dw2)
        if (not capturing) and (not use_fixed_weights) and torch.cuda.get_sync_debug_mode() != 0:
            # Avoid triggering a new graph capture under strict zero-sync debug mode
            # when caller passes freshly allocated weight pointers not yet in the cache.
            dw_key = (0, 0) if (wgrad_mode == "none" or graph_dw1 is None) else (graph_dw1.data_ptr(), graph_dw2.data_ptr())
            if self.recompute_fc1 and isinstance(forward_weights, MoeEpNvfp4FusedForwardWeights):
                f_inter = True
                w_t = forward_weights.fc1_weight
                sf_t = forward_weights.fc1_weight_sf
                if w_t.is_contiguous() and w_t.data_ptr() % 16 == 0 and sf_t.is_contiguous() and sf_t.data_ptr() % 16 == 0:
                    fc1_ptrs = (w_t.data_ptr(), sf_t.data_ptr())
                else:
                    fc1_ptrs = (self.recomp_fc1_gemm.fallback_weights.data_ptr(), self.recomp_fc1_gemm.expert_sf.data_ptr())
            else:
                f_inter = False
                if not self.recompute_fc1:
                    fc1_ptrs = (0, 0)
                else:
                    fc1_d = forward_weights.fc1.data
                    fc1_d_ptr = fc1_d.data_ptr() if (fc1_d.is_contiguous() and fc1_d.data_ptr() % 16 == 0) else self.recomp_fc1_gemm.fallback_weights.data_ptr()
                    fc1_ptrs = (fc1_d_ptr, self.recomp_fc1_gemm.expert_sf.data_ptr())
            g1 = self.gemms[TILE, self.h, 2 * self.i]
            g2 = self.gemms[TILE, self.i, self.h]
            w1_d, w1_s = weights.w1_transpose.data, weights.w1_transpose.scale
            w2_d, w2_s = weights.w2_transpose.data, weights.w2_transpose.scale
            w1_d_ptr = w1_d.data_ptr() if (w1_d.is_contiguous() and w1_d.data_ptr() % 16 == 0) else g1.fallback_weights.data_ptr()
            w2_d_ptr = w2_d.data_ptr() if (w2_d.is_contiguous() and w2_d.data_ptr() % 16 == 0) else g2.fallback_weights.data_ptr()
            w1_sf_ptr = (
                w1_s.data_ptr()
                if (weights.scales_swizzled and g1.expert_sf_pad is None and w1_s.is_contiguous() and w1_s.data_ptr() % 16 == 0)
                else g1.expert_sf.data_ptr()
            )
            w2_sf_ptr = (
                w2_s.data_ptr()
                if (weights.scales_swizzled and g2.expert_sf_pad is None and w2_s.is_contiguous() and w2_s.data_ptr() % 16 == 0)
                else g2.expert_sf.data_ptr()
            )
            probe_wkey = (w1_d_ptr, w1_sf_ptr, w2_d_ptr, w2_sf_ptr, fc1_ptrs[0], fc1_ptrs[1])
            fallback_wkey = (
                g1.fallback_weights.data_ptr(),
                g1.expert_sf.data_ptr(),
                g2.fallback_weights.data_ptr(),
                g2.expert_sf.data_ptr(),
                0 if not self.recompute_fc1 else self.recomp_fc1_gemm.fallback_weights.data_ptr(),
                0 if not self.recompute_fc1 else self.recomp_fc1_gemm.expert_sf.data_ptr(),
            )
            eff_probe = None if probe_wkey == fallback_wkey else probe_wkey
            if (overlap, f_inter, wgrad_mode, dw_key[0], dw_key[1], eff_probe) not in self.eager_graphs and (
                overlap,
                f_inter,
                wgrad_mode,
                dw_key[0],
                dw_key[1],
                None,
            ) in self.eager_graphs:
                use_fixed_weights = True
        bank2 = self.gemms[TILE, self.i, self.h].bind_dgrad(weights.w2_transpose, fixed_address=use_fixed_weights, scales_swizzled=weights.scales_swizzled)
        bank1 = self.gemms[TILE, self.h, 2 * self.i].bind_dgrad(weights.w1_transpose, fixed_address=use_fixed_weights, scales_swizzled=weights.scales_swizzled)
        banks = bank1, bank2
        fc1_fwd_bank = None
        fc1_fwd_sf = None
        fc1_interleaved = False
        if self.recompute_fc1:
            fc1_fwd_bank, fc1_fwd_sf, fc31_alpha, fc1_interleaved = self._bind_recomp_fc1(forward_weights, fixed_address=use_fixed_weights)
            self.recomp_alpha.copy_(fc31_alpha)
            self.recomp_fc1_norm.copy_(record.activation_norms[:, 1])
            self.recomp_x_ptrs[0].fill_(record.fc1_a.data_ptr())
            self.recomp_x_ptrs[1].fill_(record.fc1_sfa.data_ptr())
        # Prepare/lookup eager graphs BEFORE exchange.begin() so any first-time
        # thread-local capture for a new pointer tuple completes prior to EP8 peer barriers.
        eager_main_entry = None
        eager_wgrad_entry = None
        if not capturing:
            if use_fixed_weights:
                eager_main_entry = self._capture_eager_graph(
                    overlap,
                    fc1_interleaved,
                    wgrad_mode,
                    graph_dw1 if wgrad_mode != "none" else None,
                    graph_dw2 if wgrad_mode != "none" else None,
                )
            else:
                g1 = self.gemms[TILE, self.h, 2 * self.i]
                g2 = self.gemms[TILE, self.i, self.h]
                weight_key = (
                    bank1[0].data_ptr(),
                    bank1[1].data_ptr(),
                    bank2[0].data_ptr(),
                    bank2[1].data_ptr(),
                    0 if fc1_fwd_bank is None else fc1_fwd_bank.data_ptr(),
                    0 if fc1_fwd_sf is None else fc1_fwd_sf.data_ptr(),
                )
                fallback_wkey = (
                    g1.fallback_weights.data_ptr(),
                    g1.expert_sf.data_ptr(),
                    g2.fallback_weights.data_ptr(),
                    g2.expert_sf.data_ptr(),
                    0 if not self.recompute_fc1 else self.recomp_fc1_gemm.fallback_weights.data_ptr(),
                    0 if not self.recompute_fc1 else self.recomp_fc1_gemm.expert_sf.data_ptr(),
                )
                if weight_key == fallback_wkey:
                    eager_main_entry = self._capture_eager_graph(
                        overlap,
                        fc1_interleaved,
                        wgrad_mode,
                        graph_dw1 if wgrad_mode != "none" else None,
                        graph_dw2 if wgrad_mode != "none" else None,
                    )
                else:
                    eager_main_entry = self._capture_eager_graph(
                        overlap,
                        fc1_interleaved,
                        wgrad_mode,
                        graph_dw1 if wgrad_mode != "none" else None,
                        graph_dw2 if wgrad_mode != "none" else None,
                        banks=banks,
                        fc1_fwd_bank=fc1_fwd_bank,
                        fc1_fwd_sf=fc1_fwd_sf,
                        weight_key=weight_key,
                    )
            if self.windowed_wgrad and dw1 is not None:
                eager_wgrad_entry = self._capture_eager_wgrad_graph(wgrad_mode, graph_dw1, graph_dw2)
        exchange.begin(dy, prob, overlap)
        if self._has_auto_norms:
            self._update_auto_backward_norms(record, weights)
        torch.searchsorted(record.expert_offsets, self.tile_starts, right=True, out=self.tile_experts)
        torch.div(record.expert_offsets[-1], TILE, rounding_mode="floor", out=self.live_tiles)
        self.group_ends.copy_(record.expert_offsets)
        exec_out = out
        if inline_only and not self.fused_grouped_out:
            # Reuse a single plan-owned fallback WGrad scratch bundle on small/non-256-aligned shapes
            # so minimal inline-WGrad bundles perform zero per-execute allocations after first use.
            if self._inline_fallback_wgrad is None:
                self._inline_fallback_wgrad = {
                    name: torch.empty(self.requirements[name][0], dtype=self.requirements[name][2], device=self.device) for name in _WGRAD_OUT_FIELDS
                }
            for buf in self._inline_fallback_wgrad.values():
                buf.record_stream(worker)
            exec_out = MoeEpTrainingBackwardOutputs(
                grad_activation=out.grad_activation,
                dprob=out.dprob,
                **self._inline_fallback_wgrad,
            )
        write_public_wgrad = exec_out.fc1_wgrad_a is not None
        if self.windowed_wgrad:
            self._bind_repack_ptrs(record, exec_out, write_public_wgrad)
        else:
            worker.wait_stream(main)
            with torch.cuda.stream(worker):
                self.repack_x.run(
                    record.fc1_a,
                    record.fc1_sfa,
                    exec_out.fc1_wgrad_a if write_public_wgrad else self._dummy_i64,
                    exec_out.fc1_wgrad_sfa if write_public_wgrad else self._dummy_u8,
                    record.activation_norms,
                    self.tile_experts,
                    self.norm_slots["x_wgrad"],
                    self.live_tiles,
                    record.route_slots if self.compact_fc1_a else None,
                    grouped_dst=self.grouped[0].b,
                    ends=self.group_ends,
                    write_public=write_public_wgrad,
                )
                if not self.recompute_fc1:
                    self.repack_a.run(
                        record.saved_a,
                        record.saved_sfa,
                        exec_out.fc2_a if write_public_wgrad else self._dummy_i64,
                        exec_out.fc2_sfa if write_public_wgrad else self._dummy_u8,
                        record.activation_norms,
                        self.tile_experts,
                        self.norm_slots["a_wgrad"],
                        self.live_tiles,
                        record.route_slots if self.compact_fc1_a else None,
                        grouped_dst=self.grouped[1].b,
                        ends=self.group_ends,
                        write_public=write_public_wgrad,
                    )
        self.read_window.bind(record)
        self.write_window.bind(exec_out)
        if w1_norm_t or self.path.dgu_norm is None:
            if w1_norm_t:
                torch.mul(weights.w1_norm.reshape(()), self.norm_slots["dgu"].reshape(()), out=self.dgrad_divisors[0])
            else:
                torch.mul(self.norm_slots["dgu"].reshape(()), weights.w1_norm, out=self.dgrad_divisors[0])
            self._assert_positive_finite(self.dgrad_divisors[0], "NVFP4 w1_norm * dgu_norm must be finite positive FP32")
        else:
            self.dgrad_divisors[0].fill_(divisor1)
        if w2_norm_t or self.path.dy_norm is None:
            if w2_norm_t:
                torch.mul(weights.w2_norm.reshape(()), self.norm_slots["dy"].reshape(()), out=self.dgrad_divisors[1])
            else:
                torch.mul(self.norm_slots["dy"].reshape(()), weights.w2_norm, out=self.dgrad_divisors[1])
            self._assert_positive_finite(self.dgrad_divisors[1], "NVFP4 w2_norm * dy_norm must be finite positive FP32")
        else:
            self.dgrad_divisors[1].fill_(divisor2)
        if capturing:
            self._live_windows(
                banks,
                overlap,
                fc1_fwd_bank=fc1_fwd_bank,
                fc1_fwd_sf=fc1_fwd_sf,
                fc1_interleaved=fc1_interleaved,
                dw1=dw1,
                dw2=dw2,
                run_wgrad=self.windowed_wgrad and dw1 is not None,
                accum_init=accumulate_wgrad,
            )
        else:
            if use_fixed_dw and accumulate_wgrad:
                graph_dw1.copy_(dw1)
                graph_dw2.copy_(dw2)
            eager_main_graph, eager_main_done = eager_main_entry
            eager_main_graph.replay()
            eager_main_done.record(main)
        exchange.reader = exchange.writer = main
        if dw1 is not None:
            worker.wait_stream(main)
            with torch.cuda.stream(worker):
                if self.windowed_wgrad:
                    if capturing:
                        with self.conditions.if_true(self._single_window):
                            self._run_window_wgrad(dw1, dw2, accumulate=accumulate_wgrad)
                    else:
                        eager_wgrad_graph, eager_wgrad_done = eager_wgrad_entry
                        eager_wgrad_graph.replay()
                        if use_fixed_dw:
                            dw1.copy_(graph_dw1)
                            dw2.copy_(graph_dw2)
                            dw1.record_stream(worker)
                            dw2.record_stream(worker)
                            graph_dw1.record_stream(worker)
                            graph_dw2.record_stream(worker)
                        eager_wgrad_done.record(worker)
                else:
                    if self.recompute_fc1 and not self.fused_recomp_grouped:
                        self.grouped[1].b.bind(exec_out.fc2_a, exec_out.fc2_sfa, self.tile_experts, self.group_ends)
                    self._grouped_wgrad(
                        exec_out.fc1_b,
                        exec_out.fc1_sfb,
                        exec_out.fc2_b,
                        exec_out.fc2_sfb,
                        dw1,
                        dw2,
                        accumulate=accumulate_wgrad,
                        skip_a_bind=self.fused_grouped_out,
                    )
                self.weight_join.record(worker)
        exchange.finish(out, count)
        grad_x, grad_p = out.grad_activation[:count], out.dprob[:count]
        if dw1 is not None:
            main.wait_event(self.weight_join)
        elif not self.windowed_wgrad:
            main.wait_stream(worker)
        if inline_only:
            return grad_x, grad_p, None
        # Packed operands and their segment boundaries must survive reuse of
        # the forward record, including when the captured routing changes.
        offsets, counts = out.wgrad_expert_offsets, out.wgrad_valid_route_counts
        if offsets is None:
            offsets, counts = record.expert_offsets.clone(), record.valid_route_counts.clone()
        else:
            offsets.copy_(record.expert_offsets)
            counts.copy_(record.valid_route_counts)
        if self._has_auto_norms:
            bundle_norms = (
                self.norm_slots["x_wgrad"].clone() if self.path.x_wgrad_norm is None else self.path.x_wgrad_norm,
                self.norm_slots["dgu"].clone() if self.path.dgu_norm is None else self.path.dgu_norm,
                self.norm_slots["a_wgrad"].clone() if self.path.a_wgrad_norm is None else self.path.a_wgrad_norm,
                self.norm_slots["dy"].clone() if self.path.dy_norm is None else self.path.dy_norm,
            )
        else:
            bundle_norms = self.encoding_norms
        operands = MoeEpTrainingWgradOperands(
            out.fc1_wgrad_a,
            out.fc1_wgrad_sfa,
            out.fc1_b,
            out.fc1_sfb,
            out.fc2_a,
            out.fc2_sfa,
            out.fc2_b,
            out.fc2_sfb,
            offsets,
            counts,
            bundle_norms,
        )
        return grad_x, grad_p, operands

    def _tile_run(self, record, out, divisors, banks, overlap, n, experts, *, fc1_fwd_bank=None, fc1_fwd_sf=None, fc1_interleaved=False):
        main = torch.cuda.current_stream()
        exchange = self.exchange
        exchange.reader = exchange.get_stream if overlap else main
        exchange.writer = exchange.put_stream if overlap else main
        # All side-stream dependencies belong to this run (including when it
        # lives inside a conditional child graph).
        exchange.reader.wait_stream(main)
        exchange.writer.wait_stream(main)
        exchange.prefetch(0, record.route_slots[:TILE])
        pending_return = None
        for tile in range(n):
            rows = slice(tile * TILE, (tile + 1) * TILE)
            e = experts[tile : tile + 1]
            slot = record.route_slots[rows]
            yt, pt = exchange.take(tile)
            self.pack_token[self.h, yt.dtype, False].run(
                yt, self.norm_slots["dy"], out.fc2_b[tile], out.fc2_sfb[tile], rng_state=self.rng_state, tile_base=self.run_base, tile_offset=tile
            )
            dy_pack = self.feature_scratch[self.h]
            self.pack_feature[self.h, yt.dtype].run(yt, self.norm_slots["dy"], *dy_pack, rng_state=self.rng_state, tile_base=self.run_base, tile_offset=tile)
            dgrad2 = self.gemms[TILE, self.i, self.h]
            da = dgrad2.dgrad(dy_pack, banks[1], e, ready=exchange.mma_ready[tile])
            # Release the preceding tile alongside this tile's FC2 MMA. The MMA
            # start event also orders all writes to the preceding return slot.
            if pending_return is not None:
                exchange.send(*pending_return, ready=exchange.mma_ready[tile])
            if tile + 1 < n:
                exchange.prefetch(tile + 1, record.route_slots[rows.stop : rows.stop + TILE])
            da.div_(divisors[1])
            if tile >= 2:
                main.wait_event(exchange.sent[tile - 2])
            dest = slice(tile % 2 * TILE, (tile % 2 + 1) * TILE)
            if self.recompute_fc1:
                rx, rxsf = self.tile_recomp_gather.run(self.recomp_x_ptrs, slot, self.run_base, tile)
                fc1_g = self.recomp_fc1_gemm
                fc1_g.direct(
                    mma_operand(rx),
                    fc1_fwd_bank,
                    rxsf,
                    fc1_fwd_sf,
                    fc1_g.output,
                    fc1_g.amax,
                    cuda.CUstream(main.cuda_stream),
                    e,
                )
                torch.index_select(self.recomp_alpha, 0, e, out=self.tile_recomp_alpha_e)
                raw_pre = fc1_g.output.squeeze(-1)
                if fc1_interleaved:
                    self.tile_recomp_pre.view(TILE, 2, (2 * self.i) // 32, 16).copy_(raw_pre.view(TILE, (2 * self.i) // 32, 2, 16).transpose(1, 2))
                    self.tile_recomp_pre.mul_(self.tile_recomp_alpha_e)
                else:
                    torch.mul(raw_pre, self.tile_recomp_alpha_e, out=self.tile_recomp_pre)
                weighted = self.activation_fwd.run(self.tile_recomp_pre, pt)
                torch.ge(slot.unsqueeze(1), 0, out=self.tile_recomp_valid)
                torch.where(self.tile_recomp_valid, weighted, self.tile_recomp_zero, out=self.tile_recomp_weighted)
                torch.index_select(self.recomp_fc1_norm, 0, e, out=self.tile_recomp_fc1_n_e)
                self.pack_a.run(self.tile_recomp_weighted, self.tile_recomp_fc1_n_e, *self.tile_recomp_a_tmp)
                self.tile_recomp_pack_a.run(
                    self.tile_recomp_a_tmp[0],
                    self.norm_slots["a_wgrad"],
                    out.fc2_a[tile],
                    out.fc2_sfa[tile],
                    source_sf=self.tile_recomp_a_tmp[1],
                    source_norm=self.tile_recomp_fc1_n_e,
                )
                dgu = self.activation_bwd.run(self.tile_recomp_pre, da, pt, self.dp[dest, 0], slot)
            else:
                dgu = self.activation_bwd.run(record.fc1_preact[rows], da, pt, self.dp[dest, 0], slot)
            gu_pack = self.feature_scratch[2 * self.i]
            self.pack_feature[2 * self.i, dgu.dtype].run(
                dgu, self.norm_slots["dgu"], *gu_pack, rng_state=self.rng_state, tile_base=self.run_base, tile_offset=tile
            )
            dgrad1 = self.gemms[TILE, self.h, 2 * self.i]
            block = dgrad1.dgrad(gu_pack, banks[0], e)
            torch.div(block, divisors[0], out=self.dx[dest])
            result = (tile, slot, self.dx[dest], self.dp[dest, 0], out.grad_activation)
            if overlap and tile + 1 < n:
                pending_return = result
            else:
                exchange.send(*result)
            self.pack_token[2 * self.i, dgu.dtype, False].run(
                dgu, self.norm_slots["dgu"], out.fc1_b[tile], out.fc1_sfb[tile], rng_state=self.rng_state, tile_base=self.run_base, tile_offset=tile
            )
            exchange.events[1][tile].record(main)
        main.wait_stream(exchange.writer)
        # finish() drains the rank once in the parent graph, after the last run.
        exchange.writer = main
        exchange.reader = main

    def _assert_positive_finite(self, value: torch.Tensor, message: str) -> None:
        v = value.reshape(())
        torch.gt(v, 0.0, out=self._div_ok)
        torch.le(v, 3.4028234663852886e38, out=self._div_pos)
        self._div_ok.logical_and_(self._div_pos)
        torch._assert_async(self._div_ok, message)

    def _update_wgrad_scale_a(self, x_norm, dgu_norm, a_norm, dy_norm) -> None:
        if self.path.dgu_norm is None or self.path.x_wgrad_norm is None:
            torch.mul(dgu_norm.reshape(1), x_norm.reshape(1), out=self._auto_tmp)
            torch.reciprocal(self._auto_tmp, out=self._auto_tmp)
            self._assert_positive_finite(self._auto_tmp, "NVFP4 1 / (dgu_norm * x_wgrad_norm) must be finite positive FP32")
            self.grouped[0].scale_a.copy_(self._auto_tmp.expand_as(self.grouped[0].scale_a))
        if self.path.dy_norm is None or self.path.a_wgrad_norm is None:
            torch.mul(dy_norm.reshape(1), a_norm.reshape(1), out=self._auto_tmp)
            torch.reciprocal(self._auto_tmp, out=self._auto_tmp)
            self._assert_positive_finite(self._auto_tmp, "NVFP4 1 / (dy_norm * a_wgrad_norm) must be finite positive FP32")
            self.grouped[1].scale_a.copy_(self._auto_tmp.expand_as(self.grouped[1].scale_a))

    def _update_auto_backward_norms(self, record, weights) -> None:
        rht_factor = 0.25 if self.path.rht_wgrad else 1.0
        if self.path.dy_norm is None:
            amax = self.exchange.dy_amax
            positive = self._div_ok.view(1)
            torch.gt(amax, 0.0, out=positive)
            torch.where(positive, amax, self._auto_one, out=self._auto_tmp)
            self._auto_tmp.reciprocal_().mul_(_AUTO_NORM_TARGET).clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
            torch.where(positive, self._auto_tmp, self._auto_one, out=self.norm_slots["dy"])
        if self.path.x_wgrad_norm is None:
            torch.mul(record.activation_norms[0:1, 0], rht_factor, out=self.norm_slots["x_wgrad"])
            self.norm_slots["x_wgrad"].clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
        if self.path.a_wgrad_norm is None:
            torch.amin(record.activation_norms[:, 1], dim=0, keepdim=True, out=self._auto_tmp)
            torch.mul(self._auto_tmp, rht_factor, out=self.norm_slots["a_wgrad"])
            self.norm_slots["a_wgrad"].clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
        if self.path.dgu_norm is None:
            if isinstance(weights.w2_norm, torch.Tensor):
                torch.mul(self.norm_slots["dy"], weights.w2_norm.reshape(1), out=self._auto_tmp)
                torch.div(self._auto_tmp, self._dgu_w2_denom, out=self.norm_slots["dgu"])
            else:
                self.norm_slots["dgu"].copy_(self.norm_slots["dy"])
            self.norm_slots["dgu"].clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
        self._update_wgrad_scale_a(
            self.norm_slots["x_wgrad"],
            self.norm_slots["dgu"],
            self.norm_slots["a_wgrad"],
            self.norm_slots["dy"],
        )

    def validate_wgrad_operands(self, bundle) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        if not isinstance(bundle, MoeEpTrainingWgradOperands):
            raise TypeError("expected MoeEpTrainingWgradOperands")
        norms = bundle.encoding_norms
        if not isinstance(norms, tuple) or len(norms) != 4:
            raise ValueError("wgrad encoding norms must match the prepared NVFP4 configuration")
        norm_tensors: dict[str, torch.Tensor] = {}
        for name, actual, expected in zip(("x_wgrad_norm", "dgu_norm", "a_wgrad_norm", "dy_norm"), norms, self.encoding_norms):
            if expected is None:
                if (
                    not isinstance(actual, torch.Tensor)
                    or actual.layout is not torch.strided
                    or actual.dtype != torch.float32
                    or actual.device != self.device
                    or actual.numel() != 1
                    or not actual.is_contiguous()
                    or actual.is_neg()
                ):
                    raise ValueError(f"auto wgrad encoding_norms {name} must be a contiguous 1-element float32 tensor on {self.device}")
                norm_tensors[f"encoding_norms.{name}"] = actual
            elif isinstance(actual, (bool, torch.Tensor)) or actual != expected:
                raise ValueError("wgrad encoding norms must match the prepared NVFP4 configuration")
        tensors = {f.name: getattr(bundle, f.name) for f in fields(bundle) if f.name != "encoding_norms"}
        req = {name: self.requirements[{"fc1_a": "fc1_wgrad_a", "fc1_sfa": "fc1_wgrad_sfa"}.get(name, name)] for name in tensors}
        _validate_named_buffers(tensors, req, device=self.device)
        return tensors, norm_tensors

    def _run_deferred_wgrad_loop(self, dw1, dw2, *, accumulate: bool):
        self.run_base.zero_()

        def run_chunk(chunk: int, accum_flag: bool):
            self.window_ends_op.run(self.group_ends, self.bounds, 0, chunk, self.slot_base, self.window_ends)
            self.grouped[1].b.bind_bound(self.tile_experts, self.window_ends, tile_base=self.slot_base)
            self.grouped[0].b.bind_bound(self.tile_experts, self.window_ends, tile_base=self.slot_base)
            self.grouped[1].run(
                dw2, None, None, self.tile_experts, self.window_ends, accumulate=accum_flag, skip_a_bind=False, use_bound_a=True, tile_base=self.slot_base
            )
            self.grouped[0].run(
                dw1, None, None, self.tile_experts, self.window_ends, accumulate=accum_flag, skip_a_bind=False, use_bound_a=True, tile_base=self.slot_base
            )

        first = self.window_widths[0]
        run_chunk(first, accumulate)
        self.run_base.add_(first)
        for width in self.window_widths:
            self._update_window_predicate(width)
            with self.conditions.while_true(self.more_tiles) as update_condition:
                run_chunk(width, True)
                self.run_base.add_(width)
                self._update_window_predicate(width)
                update_condition()

    @torch.no_grad()
    def wgrad(self, bundle, dw1, dw2, *, accumulate: bool = False):
        tensors, norm_tensors = self.validate_wgrad_operands(bundle)
        self.check_gradients(dw1, dw2)
        validate_training_non_aliasing(dict(tensors, dw1=dw1, dw2=dw2))
        if norm_tensors:
            validate_readonly_against_outputs(norm_tensors, {"dw1": dw1, "dw2": dw2})
        if accumulate or self.windowed_wgrad:
            for g_op in self.grouped:
                g_op.prepare_accumulate()
        if norm_tensors:
            for name, t in norm_tensors.items():
                self._assert_positive_finite(t, f"NVFP4 {name} must be finite positive FP32")
        if self._has_auto_norms:
            bn = bundle.encoding_norms
            x_n = bn[0] if self.path.x_wgrad_norm is None else self.norm_slots["x_wgrad"]
            dgu_n = bn[1] if self.path.dgu_norm is None else self.norm_slots["dgu"]
            a_n = bn[2] if self.path.a_wgrad_norm is None else self.norm_slots["a_wgrad"]
            dy_n = bn[3] if self.path.dy_norm is None else self.norm_slots["dy"]
            self._update_wgrad_scale_a(x_n, dgu_n, a_n, dy_n)
        torch.searchsorted(bundle.expert_offsets, self.tile_starts, right=True, out=self.tile_experts)
        if not self.windowed_wgrad:
            self._bind_saved_wgrad(bundle.expert_offsets, bundle.fc1_a, bundle.fc1_sfa, bundle.fc2_a, bundle.fc2_sfa)
            self._grouped_wgrad(bundle.fc1_b, bundle.fc1_sfb, bundle.fc2_b, bundle.fc2_sfb, dw1, dw2, accumulate=accumulate)
            return
        self.group_ends.copy_(bundle.expert_offsets)
        torch.div(bundle.expert_offsets[-1], TILE, rounding_mode="floor", out=self.live_tiles)
        self.grouped[1].b.bind_ptrs(bundle.fc2_a, bundle.fc2_sfa)
        self.grouped[0].b.bind_ptrs(bundle.fc1_a, bundle.fc1_sfa)
        self.grouped[1].a.bind_ptrs(bundle.fc2_b, bundle.fc2_sfb)
        self.grouped[0].a.bind_ptrs(bundle.fc1_b, bundle.fc1_sfb)
        if torch.cuda.is_current_stream_capturing():
            self._run_deferred_wgrad_loop(dw1, dw2, accumulate=accumulate)
        else:
            use_fixed_dw = self._eager_dw_evictions >= 4
            graph_dw1, graph_dw2 = self._get_fixed_dw(dw1, dw2) if use_fixed_dw else (dw1, dw2)
            if use_fixed_dw and accumulate:
                graph_dw1.copy_(dw1)
                graph_dw2.copy_(dw2)
            graph, done_event = self._capture_eager_deferred_wgrad_graph(accumulate, graph_dw1, graph_dw2)
            graph.replay()
            if use_fixed_dw:
                dw1.copy_(graph_dw1)
                dw2.copy_(graph_dw2)
            done_event.record(torch.cuda.current_stream())

    def _bind_saved_wgrad(self, ends, x, sx, a, sa):
        # X/A depend only on this microbatch's forward record. Prepare the
        # native K-grouped layout while the main stream produces dY and dGU.
        self.group_ends.copy_(ends)
        self.grouped[1].b.bind(a, sa, self.tile_experts, self.group_ends)
        self.grouped[0].b.bind(x, sx, self.tile_experts, self.group_ends)

    def _grouped_wgrad(self, gu, sgu, y, sy, dw1, dw2, *, accumulate: bool = False, skip_a_bind: bool = False):
        self.grouped[1].run(dw2, y, sy, self.tile_experts, self.group_ends, accumulate=accumulate, skip_a_bind=skip_a_bind)
        self.grouped[0].run(dw1, gu, sgu, self.tile_experts, self.group_ends, accumulate=accumulate, skip_a_bind=skip_a_bind)

    def check_gradients(self, dw1, dw2):
        e = self.topology.experts_per_rank
        for name, weight, shape in (("dw1", dw1, (e, 2 * self.i, self.h)), ("dw2", dw2, (e, self.h, self.i))):
            if not isinstance(weight, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor, got {type(weight).__name__}")
            if weight.shape != shape or weight.dtype != torch.float32 or weight.device != self.device or not weight.is_contiguous():
                raise ValueError(f"expected contiguous FP32 weight gradient of shape {shape} on {self.device}")
            if weight.is_neg():
                raise ValueError("NVFP4 weight gradient buffers must not be lazy-negative views")
            if weight.data_ptr() % 16:
                raise ValueError("NVFP4 weight gradient buffers must be 16-byte aligned")
