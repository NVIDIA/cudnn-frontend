# SM107 D128 per-tensor FP8 swap-AB

This architecture contract reuses the device body and configuration in
`../../sm100/d128_fp8_swap_ab/`. There is no second device implementation here.
It serves D64 / D128 decode and paged D256 decode; public records fix the swap-AB geometry.
