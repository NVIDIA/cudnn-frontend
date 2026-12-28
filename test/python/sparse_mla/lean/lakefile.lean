-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0
--
-- Adapted from FlashInfer's flashinfer/batch_invariant/lean/lakefile.lean (2cc98cb7b792).
import Lake
open Lake DSL

package sparse_mla where
  weakLeanArgs := #["--tstack=65536"]

@[default_target]
lean_lib BIKernels

lean_exe mlasparseconformance where
  root := `MlaSparseMain

lean_exe axioms where
  root := `Axioms
  supportInterpreter := true
