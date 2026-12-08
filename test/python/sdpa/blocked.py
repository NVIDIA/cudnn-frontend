# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Blocked tests configuration
# Format: "test_name": {"sms": ["SM_90", "SM_100"], "cudnn_versions": ["91100"], "reason": "..."}
# - sms: List of GPU architectures to block on (e.g., "SM_90", "SM_100")
# - cudnn_versions: List of cuDNN versions to block on (e.g., "91100")
# - reason: What fails and the issue that tracks it; blocked_reason() reports it as "skip until fix: ..."
# If sms or cudnn_versions is None or missing, the test is blocked on all values for that field.

# fmt: off

BLOCKED_TESTS = {
    # Example entries:
    # "test_sdpa_random_bwd[test64]": {"sms": ["SM_90", "SM_100"], "cudnn_versions": ["91100"]},
    # "test_sdpa_random_bwd[test65]": {"sms": ["SM_100"], "cudnn_versions": ["91100", "91000"]},
    # "test_sdpa_random_bwd[test66]": {"sms": ["SM_80"]},
    # "test_sdpa_random_bwd[test67]": {"cudnn_versions": ["90000"]},
    # "test_sdpa_random_bwd[test68]": {},

    # cuDNN 9.28.1: bias + padding mask, d = 256, one batch with seq_len_kv = 14. The unified forward leaves the bias
    # of key columns past a short sequence undefined, so that batch's O and Stats come back NaN in amounts that change
    # from run to run. Fixed in cuDNN 9.29. Remove this entry when no lane runs cuDNN 9.28.1.
    "test_sdpa_random_bwd_bias_L0[test9]": {
        "sms": ["SM_100", "SM_103", "SM_107"],
        "cudnn_versions": ["92801"],
        "reason": "cuDNN 9.28.1 returns NaN from the unified forward with a bias and a padding mask (#2937)",
    },
}


def show_blocked_tests(blocked_tests, gpu_arch, cudnn_ver):
    print(f"\n\nBlocked tests on {gpu_arch} and cudnn_ver={cudnn_ver}:")
    if blocked_tests:
        for index, test in enumerate(blocked_tests):
            print(f"{index+1:<4} : {test}")
    else:
        print("[empty]")

def fetch_blocked_tests(gpu_arch, cudnn_ver):
    """
    Returns a list of test names that should be blocked for the given GPU architecture
    and cuDNN version.
    """
    assert type(gpu_arch) == type(cudnn_ver) == str, "expecting strings"
    blocked_tests = []
    for test, config in BLOCKED_TESTS.items():
        sms = config.get("sms")
        libs = config.get("cudnn_versions")
        if (test not in blocked_tests) and (sms is None or gpu_arch in sms) and (libs is None or cudnn_ver in libs):
            blocked_tests.append(test)
    return blocked_tests

def blocked_reason(test):
    """
    Returns the skip reason of a blocked test: "skip until fix: <its entry's reason>",
    or "blocked test: <name>" for an entry without one.
    """
    reason = BLOCKED_TESTS.get(test, {}).get("reason")
    return f"skip until fix: {reason}" if reason else f"blocked test: {test}"
