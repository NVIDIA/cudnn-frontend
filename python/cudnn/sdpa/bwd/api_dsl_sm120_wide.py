# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM120 native wide backward with independent gradient-column CTAs."""

from .api_dsl import SdpaBwdDslSm80, _SM80_BWD_FLAVOR_DIMS
from .d128_contract import validate_signed_scale
from .sm120_wide_contract import WIDE576_DQK_MAX, validate_bounds


class SdpaBwdDslSm120Wide(SdpaBwdDslSm80):
    # A pair up to (512, 512) keeps the (512, 512) geometry; 512 < D_QK <= 576 takes the second one.
    _native_flavor_dims = {**_SM80_BWD_FLAVOR_DIMS, "wide": (512, 512), "wide576": (WIDE576_DQK_MAX, 512)}
    _native_template_overrides = (("qo_stages", 1), ("dq_smem_coalesce", False), ("tile_q", 16), ("tile_kv", 16), ("warps_per_sg", 1), ("grad_dim_splits", 2))

    def _check_native_device(self, capability, device):
        self._not_implemented_error_if(capability not in ((12, 0), (12, 1)), f"SM120 wide backward requires cc 12.0 or 12.1; got {capability} on {device}")

    def _check_native_tiles(self):
        self._value_error_if(self.tile_m not in (None, 16) or self.tile_n not in (None, 16), "SM120 wide backward requires native 16x16 tiles")

    def _check_native_scale(self, scale):
        validate_signed_scale(self.scale_softmax if scale is None else scale)

    def _use_sm120_d512_8warp(self) -> bool:
        return type(self) is SdpaBwdDslSm120Wide and not self.thd

    def compile(self) -> None:
        self._ensure_support_checked()
        if not self._use_sm120_d512_8warp():
            return super().compile()
        self._logger.debug("Entering compile (SM120 8-warp wide)")
        from .kernels.sm120.d512_half import host as wide_host, kernel as wide_kernel
        from .prepared_sm80 import build_spec

        self._kmod = wide_kernel
        has_swa = bool(self.swa_window_runtime > 0 or (self.window_size_left is not None and self.window_size_left >= 0))
        self._prepared = build_spec(
            self,
            None,
            host_compile=wide_host.compile_host,
            extra_key=dict(
                dtype=str(self.dtype),
                causal=bool(self.is_causal),
                bottom_right=bool(self.causal_bottom_right),
                has_swa=has_swa,
            ),
        )
        self._compiled_kernel = self._prepared.artifact
        self._logger.debug("compile completed (SM120 8-warp wide)")

    def scratch_workspace_bytes(self) -> int:
        self._ensure_support_checked()
        if not self._use_sm120_d512_8warp():
            return super().scratch_workspace_bytes()
        from .kernels.sm120.d512_half.host import workspace_regions

        return workspace_regions(self)[1]

    def check_support(self):
        b, h, sq, dq = self.q_desc.shape
        _, hk, skv, _ = self.k_desc.shape
        validate_bounds(
            b,
            h,
            hk,
            sq,
            skv,
            dq,
            self.v_desc.shape[-1],
            self.max_total_seq_len_q,
            self.max_total_seq_len_kv,
            self.scale_softmax,
            self.thd,
            self.deterministic,
        )
        self._not_implemented_error_if(
            self._has_bias or self.sink_desc is not None or self.dsink_desc is not None, "SM120 wide backward bias and sink operands are not yet qualified"
        )
        self._not_implemented_error_if(self._has_rope, "SM120 wide backward does not support RoPE")
        return super().check_support()
