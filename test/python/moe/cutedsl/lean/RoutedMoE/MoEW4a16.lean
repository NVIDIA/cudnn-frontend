-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0

import RoutedMoE.MoE

/-! # W4A16 routed MoE

The model assumes a fixed decoder from packed MXFP4 codes and their UE8M0 scales to a
BF16 column. It proves that staging this column in the grouped GEMM preserves the BF16
fold. The implementation of the decoder and the hardware MMA are outside this proof.
-/

namespace BIK.MoEW4a16
open BIK.MoE

/-- Opaque identity of the stored codes and scales of one expert column. -/
structure W4Col where
  id : Nat

/-- Each block of K supplies `kb` consecutive mma16 steps on the decoded column. -/
def groupedRowW4 (dec : W4Col → GEMM.ColData) (cfg : GEMM.Config) (S : Nat) (prev : GEMM.GTerm)
    (a : GEMM.RowData) (w : W4Col) (kb nblk : Nat) : GEMM.GTerm :=
  GEMM.tileResult cfg S prev a (dec w) kb nblk

/-- The result agrees with the BF16 grouped row for any expert assignment, load and position. -/
theorem grouped_is_bf16_on_decoded (dec : W4Col → GEMM.ColData) (cfg : GEMM.Config) (S : Nat)
    (prev : GEMM.GTerm) (g : Nat → Nat × Nat) (l p : Nat → Nat)
    (a : GEMM.RowData) (w : W4Col) (kb nblk : Nat) :
    groupedRowW4 dec cfg S prev a w kb nblk = groupedRow g l p a (dec w) (nblk * kb) := by
  rw [groupedRowW4, GEMM.tileResult_eq_kfold, MoE.grouped_eq_dense]

/-- The token tile, pipeline depth and previous tile can all change with the batch. -/
theorem grouped_placement_irrelevant (dec : W4Col → GEMM.ColData) (c₁ c₂ : GEMM.Config) (S₁ S₂ : Nat)
    (p q : GEMM.GTerm) (a : GEMM.RowData) (w : W4Col) (kb₁ n₁ kb₂ n₂ : Nat) (sameK : n₁ * kb₁ = n₂ * kb₂) :
    groupedRowW4 dec c₁ S₁ p a w kb₁ n₁ = groupedRowW4 dec c₂ S₂ q a w kb₂ n₂ := by
  unfold groupedRowW4
  rw [GEMM.tileResult_eq_kfold, GEMM.tileResult_eq_kfold, sameK]

/-- One 256-element decode stage consumes the same K steps as two 128-element stages. -/
theorem stage_width_irrelevant (dec : W4Col → GEMM.ColData) (c₁ c₂ : GEMM.Config) (S₁ S₂ : Nat)
    (p q : GEMM.GTerm) (a : GEMM.RowData) (w : W4Col) (nblk : Nat) :
    groupedRowW4 dec c₁ S₁ p a w 16 nblk = groupedRowW4 dec c₂ S₂ q a w 8 (2 * nblk) := by
  apply grouped_placement_irrelevant
  omega

/-- GEMM1 uses the BF16 `gluT` or `actElemT` chain. GEMM2 converts the accumulator directly. -/
def gemm2T (acc : MTerm) : MTerm := .cvt "bf16" acc

/-- Fields of `blocks.swap_w4a16.is_w4a16_record` represented by the shared GEMM model. -/
def w4SwapOK (cfg : GEMM.Config) : Bool :=
  cfg.swapAb && cfg.tm == 128 &&
  (cfg.tn == 8 || cfg.tn == 16 || cfg.tn == 32 || cfg.tn == 64 || cfg.tn == 128) &&
  cfg.clusterM == 1 && cfg.clusterN == 1 && !cfg.twoCta && cfg.swizzle == 1 && cfg.clusterK == 1 && !cfg.ctaChunks

theorem bf16_swapped_128_are_w4 : (swappedSpace.filter (fun c => c.tm == 128)).all w4SwapOK = true := by decide

theorem w4_not_dense (cfg : GEMM.Config) (h : w4SwapOK cfg = true) : GEMM.ConfigOK cfg = false := by
  cases hs : cfg.swapAb with
  | false => simp [w4SwapOK, hs] at h
  | true => simp [GEMM.ConfigOK, hs]

theorem w4_no_192 (cfg : GEMM.Config) (h : cfg.tn = 192) : w4SwapOK cfg = false := by
  simp [w4SwapOK, h]

theorem w4_no_256 (cfg : GEMM.Config) (h : cfg.tn = 256) : w4SwapOK cfg = false := by
  simp [w4SwapOK, h]

end BIK.MoEW4a16
