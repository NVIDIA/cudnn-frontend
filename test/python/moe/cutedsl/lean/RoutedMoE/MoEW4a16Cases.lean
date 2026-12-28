-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0

import RoutedMoE.MoEW4a16

namespace BIK

/-- `Conformance.lean` compares these terms with the Python BF16 epilogues on the same leaves. -/
def moeW4a16Cases : List (String × MoE.MTerm) :=
  let g := MoE.MTerm.leaf "g" [0, 0]
  let u := MoE.MTerm.leaf "u" [0, 0]
  [("gemm2", MoEW4a16.gemm2T (.leaf "acc2" [0, 0])),
   ("gemm1_swiglu", MoE.gluT .silu g u),
   ("gemm1_gelu_tanh", MoE.gluT .geluTanh g u),
   ("gemm1_situ_kimi", MoE.gluT (.situ "4.0" (some "25.0") none) g u),
   ("gemm1_relu2", MoE.actElemT .relu2 u),
   ("gemm1_identity", MoE.actElemT .identity u)]

theorem moe_w4a16_gemm2 : (MoEW4a16.gemm2T (.leaf "acc2" [0, 0])).sexpr = "(cvt bf16 (acc2 0 0))" := by decide +kernel

def moeW4a16SwapSpace : List GEMM.Config :=
  [8, 16, 32, 64, 128].map fun tn => ⟨128, tn, 1, 1, false, true, 1, false, 1, true⟩

theorem moe_w4a16_swap_space_ok : moeW4a16SwapSpace.all MoEW4a16.w4SwapOK = true := by decide +kernel

theorem moe_w4a16_swap_space_invariant :
    ∀ c₁ ∈ moeW4a16SwapSpace, ∀ c₂ ∈ moeW4a16SwapSpace, ∀ (S₁ S₂ : Nat) (p q : GEMM.GTerm)
    (a : GEMM.RowData) (b : GEMM.ColData) (kb nblk : Nat),
    GEMM.tileResult c₁ S₁ p a b kb nblk = GEMM.tileResult c₂ S₂ q a b kb nblk :=
  GEMM.space_invariant moeW4a16SwapSpace

end BIK
