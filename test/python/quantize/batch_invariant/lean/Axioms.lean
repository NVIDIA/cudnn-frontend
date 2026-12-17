-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/Axioms.lean (26075a1331ff).
import Lean
import BIKernels
/-! `lake exe axioms`: the enforced axiom policy of the library.

Every declaration of the `BIKernels.*` modules is checked:

* `sorryAx` anywhere fails the build;
* a theorem may depend on Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`) and on nothing else,
  except the named theorems in `decidedTheorems` below, which are decided by `native_decide` and therefore depend on
  `Lean.ofReduceBool` as well: the axiom that `Lean.reduceBool c = true` implies `c = true`, i.e. it trusts the
  compiled evaluator (Lean's code generator and interpreter) for the evaluation of these closed Boolean terms.

The quantization cases (`BIKernels.QuantCases`) and every module they import use kernel `decide`, except the 24 NVFP4
4over6 error-term list theorems in `decidedTheorems` below: a `native_decide` added anywhere else fails this check until
it is named there. -/
open Lean

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]
def decidedAxiom : Name := ``Lean.ofReduceBool
/-- The named `native_decide` theorems: the NVFP4 4over6 error-term lists (16 strings of up to 7 KB per theorem). -/
def decidedTheorems : List Name :=
  [``BIK.q46_16_nvfp4_quant_4over6_mae_t4, ``BIK.q46_16_nvfp4_quant_4over6_mae_t6, ``BIK.q46_16_nvfp4_quant_4over6_mse_t4, ``BIK.q46_16_nvfp4_quant_4over6_mse_t6,
   ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e448_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e448_t6, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e256_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mae_e256_t6,
   ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e448_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e448_t6, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e256_t4, ``BIK.q46_16_nvfp4_quant_pertoken_4over6_mse_e256_t6,
   ``BIK.q46_48_nvfp4_quant_4over6_mae_t4, ``BIK.q46_48_nvfp4_quant_4over6_mae_t6, ``BIK.q46_48_nvfp4_quant_4over6_mse_t4, ``BIK.q46_48_nvfp4_quant_4over6_mse_t6,
   ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e448_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e448_t6, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e256_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mae_e256_t6,
   ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e448_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e448_t6, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e256_t4, ``BIK.q46_48_nvfp4_quant_pertoken_4over6_mse_e256_t6]
def moduleOf (env : Environment) (n : Name) : Option Name :=
  match env.getModuleIdxFor? n with
  | some idx => env.header.moduleNames[idx.toNat]?
  | none => none

def isOurs (m : Option Name) : Bool :=
  match m with
  | some m => m.toString.startsWith "BIKernels"
  | none => false

/-- Compiler-generated auxiliaries (`_cstage1` / `_cstage2` stages carrying `lcProof` / `lcUnreachable`, `_spec_n`
specialisations, `_elambda_n` closures, the `_auxLemma.n` helpers `native_decide` emits for a decided theorem, the
`_private` prefix of derived instances) are not proofs: every user theorem they belong to is checked by its own name. -/
def isGenerated (n : Name) : Bool :=
  n.components.any fun c => c.toString.startsWith "_"

def main : IO UInt32 := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `BIKernels }] {} 0
  let mut failures : Array String := #[]
  let mut checked := 0
  let mut decided := 0
  let mut sorries := 0
  for (n, _) in env.constants.toList do
    let m := moduleOf env n
    unless isOurs m do continue
    if isGenerated n then continue
    let (_, st) := ((CollectAxioms.collect n).run env).run {}
    checked := checked + 1
    if st.axioms.contains ``sorryAx then
      sorries := sorries + 1
      failures := failures.push s!"{n}: depends on sorryAx"
    let allowDecided := decidedTheorems.contains n
    if st.axioms.contains decidedAxiom then decided := decided + 1
    for a in st.axioms do
      if a == ``sorryAx then continue
      if standardAxioms.contains a then continue
      if a == decidedAxiom && allowDecided then continue
      failures := failures.push s!"{n}: axiom {a} is outside the policy (module {m.getD .anonymous})"
  IO.println s!"axioms check: {checked} user declarations of BIKernels.*, {decided} named table theorems decided by native_decide (Lean.ofReduceBool), {sorries} with sorry, {failures.size} violations"
  for f in failures do
    IO.eprintln s!"  VIOLATION {f}"
  return (if failures.isEmpty then 0 else 1)
