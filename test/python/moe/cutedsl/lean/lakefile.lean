-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
-- SPDX-License-Identifier: Apache-2.0

import Lake
open Lake DSL

package «routed-moe» where
  weakLeanArgs := #["--tstack=65536"]

require bikernels from "../../../quantize/batch_invariant/lean"

@[default_target]
lean_lib RoutedMoE
