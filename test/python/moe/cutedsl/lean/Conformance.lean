-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import RoutedMoE

open BIK

def main : IO Unit := do
  let x := MoE.MTerm.sym "acc"
  let s := MoE.MTerm.sym "scale"
  let m := MoE.MTerm.sym "multiplier"
  let terms := [
    ("bf16", MoE.actElemT .relu2 x),
    ("fp8_input", MoEFp8.quantE4m3T x m),
    ("fp8_intermediate", MoEFp8.actQuantE4m3T .relu2 x s m),
    ("nvfp4", MoENvfp4.actScaledT .relu2 x (MoENvfp4.w4a4RowScale s m)),
    ("mx", MoEMxfp4.mxActT .relu2 x),
    ("combine", MoE.combineT [x, s, m] [m, x, s])]
  for (name, term) in terms do
    IO.println s!"{name} {term.sexpr}"
  for (name, term) in moeW4a16Cases do
    IO.println s!"w4a16_{name} {term.sexpr}"
  for c in moeW4a16SwapSpace do
    IO.println s!"w4a16_tile_{c.tn} ⟨{c.tm}, {c.tn}, {c.clusterM}, {c.clusterN}, {c.twoCta}, {c.rasterM}, {c.swizzle}, {c.ctaChunks}, {c.clusterK}, {c.swapAb}⟩"
