-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/Axioms.lean (26075a1331ff), via
-- test/python/quantize/batch_invariant/lean/Axioms.lean.

import Lean
import BIRmsNorm
/-! `lake exe axioms`: every declaration of the `BIRmsNorm.*` modules depends on Lean's standard axioms (`propext`,
`Classical.choice`, `Quot.sound`) and nothing else: no `sorryAx`, no `Lean.ofReduceBool` (`native_decide`). -/
open Lean

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

def moduleOf (env : Environment) (n : Name) : Option Name :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx.toNat]?
  | none => none

def isOurs (m : Option Name) : Bool :=
  match m with
  | some m => m.toString.startsWith "BIRmsNorm"
  | none => false

/-- Compiler-generated auxiliaries are not proofs; every user theorem is checked by its own name. -/
def isGenerated (n : Name) : Bool :=
  n.components.any fun c => c.toString.startsWith "_"

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `BIRmsNorm }] {} 0
  let mut failures : Array String := #[]
  let mut checked := 0
  for (n, _) in env.constants.toList do
    let m := moduleOf env n
    unless isOurs m do continue
    if isGenerated n then continue
    let (_, st) := ((CollectAxioms.collect n).run env).run {}
    checked := checked + 1
    for a in st.axioms do
      unless standardAxioms.contains a do
        failures := failures.push s!"{n}: axiom {a} (module {m.getD .anonymous})"
  IO.println s!"axioms check: {checked} user declarations of BIRmsNorm.*, {failures.size} violations"
  for f in failures do
    IO.eprintln s!"  VIOLATION {f}"
  return (if failures.isEmpty then 0 else 1)
