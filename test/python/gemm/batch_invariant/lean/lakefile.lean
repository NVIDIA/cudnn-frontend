-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Lake
open Lake DSL

package bigemm

require bikernels from "../../../quantize/batch_invariant/lean"

@[default_target]
lean_lib BIGemm

lean_exe axioms where
  root := `Axioms
  supportInterpreter := true
