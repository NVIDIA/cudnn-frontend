-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/Axioms.lean (83cb8dac1).
import Lean
import SdpaBI
/-! `lake exe axioms`: every declaration of the `SdpaBI.*` modules may depend on Lean's standard axioms (`propext`,
`Classical.choice`, `Quot.sound`) and nothing else, except the named theorems in `decidedTheorems`, decided by
`native_decide` and therefore also trusting `Lean.ofReduceBool` (the compiled evaluator). `sorryAx` fails the check. -/
open Lean

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]
def decidedAxiom : Name := ``Lean.ofReduceBool
def decidedTheorems : List Name := [``SdpaBI.sm90SumOrder_perm, ``SdpaBI.sm100SumOrder_perm]

def isOurs (env : Environment) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx => (env.header.moduleNames[idx.toNat]?.map (·.toString.startsWith "SdpaBI")).getD false
  | none => false

/-- Compiler-generated auxiliaries are not proofs; each user theorem is checked by its own name. -/
def isGenerated (n : Name) : Bool := n.components.any fun c => c.toString.startsWith "_"

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `SdpaBI }] {} 0
  let mut failures : Array String := #[]
  let mut checked := 0
  for (n, _) in env.constants.toList do
    unless isOurs env n do continue
    if isGenerated n then continue
    let (_, st) := ((CollectAxioms.collect n).run env).run {}
    checked := checked + 1
    for a in st.axioms do
      if standardAxioms.contains a then continue
      if a == decidedAxiom && decidedTheorems.contains n then continue
      failures := failures.push s!"{n}: axiom {a} is outside the policy"
  IO.println s!"axioms check: {checked} declarations of SdpaBI.*, {failures.size} violations"
  for f in failures do
    IO.eprintln s!"  VIOLATION {f}"
  return (if failures.isEmpty then 0 else 1)
