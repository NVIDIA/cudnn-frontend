# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native SM107 paging qualification, separate from shared loader helpers."""

import pytest

from frost_test_utils import requires_dsl


@pytest.mark.L0
@requires_dsl
class TestNativeD128DensePaged:
    import native_d128_dense_paged_sm107_checks as _checks

    test_dense_replay = staticmethod(_checks.test_dense_replay)
    test_page_boundaries = staticmethod(_checks.test_page_boundaries)

    from native_d128_dense_paged_determinism import test_replay_batch_and_golden as _determinism
    from native_d128_dense_paged_determinism import test_whole_group_replay_batch_and_golden as _whole_group
    from native_d128_dense_paged_determinism import test_d192_whole_group_replay_batch as _d192_whole_group

    test_replay_batch_and_golden = staticmethod(_determinism)
    test_whole_group_replay_batch_and_golden = staticmethod(_whole_group)
    test_d192_whole_group_replay_batch = staticmethod(_d192_whole_group)

    from native_d128_dense_paged_determinism import test_shared_single_q_replay_batch_and_golden as _shared_determinism

    test_shared_single_q_replay_batch_and_golden = staticmethod(_shared_determinism)


@pytest.mark.L0
@requires_dsl
class TestNativeD512HalfPaged:
    import native_d512_paged_sm107_checks as _checks

    test_dense = staticmethod(_checks.test_dense)
    test_boundaries = staticmethod(_checks.test_boundaries)
    test_determinism = staticmethod(_checks.test_determinism)
    test_admission_and_config_boundaries = staticmethod(pytest.mark.cpu_only_test(_checks.test_admission_and_config_boundaries))


@pytest.mark.L0
@requires_dsl
class TestPagedThdWide:
    from native_d64_paged_thd_determinism import test_wide_thd_batch_and_golden as _wide

    test_wide_thd_batch_and_golden = staticmethod(_wide)


@pytest.mark.L0
@requires_dsl
class TestNativeD576Half:
    import native_d576_sm107_checks as _checks

    test_shared_mla_record = staticmethod(_checks.test_shared_mla_record)

    test_admission = staticmethod(pytest.mark.cpu_only_test(_checks.test_admission))

    test_paged = staticmethod(_checks.test_dense)
    test_nonpaged = staticmethod(_checks.test_nonpaged)
    test_boundaries = staticmethod(_checks.test_boundaries)
    test_determinism = staticmethod(_checks.test_determinism)
