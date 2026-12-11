# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convolution placement using measured family rules, following SDPA forward.

Depthwise thresholds were fitted on 240 public training cells on
SM100 (148 SMs, 1000 W limit) and SM107 (208 SMs, 2300 W limit). CUDA-graph replay
compares the backend heuristic pick with the first FROST plan, GPU time only,
warm and 512 MiB-flushed. Each cell uses 11 interleaved samples of 50 replays.
Clock locking was unavailable; both arms share one allocation and telemetry
is retained. Ratios below are backend/FROST, so values above one favor FROST.
Re-evaluate offline when kernels or backend versions change. Unit tests use
synthetic verdicts, not measured workload winners.
SM103 runs the same thresholds as SM100, not re-measured.

The public split uses training seed 208791811 and validation seed 208791812,
with disjoint geometry; validation does not fit these rules. Each training
dtype/filter/stride/padding stratum has ten cells. The measured envelope is
batch 1..32, channels 32..1152 (16-aligned), H7..379, W7..634, padding 0..2,
3x3/5x5, stride 1/2, and at most 2**27 input/output elements. Inside it,
the first fitted candidate leads except for these broad mixed-win regions:

* SM100 output below 2**20 elements -> TRAIL. Cells 010/018/049/163/192/238
  tie flushed (9,216..737,280 output elements); 022/027/066/205 lose
  (15,360..71,424 elements, warm 0.899..1.015/flushed 0.798..0.996).
  The 91 cells in this region span warm 0.899..4.677/flushed 0.798..4.000.
* SM107 output below 2**17 for 3x3, or 2**21 for 5x5 -> TRAIL. For 3x3,
  cells 027/193/205 have 9,504..71,424 elements and warm 0.886..1.168/
  flushed 0.699..0.997. For 5x5, cells 022/045/098/198/209 have
  15,360..1,431,040 elements and warm 0.981..1.274/flushed 0.941..1.000.
  Together these 74 cells span warm 0.884..3.460/flushed 0.699..3.201.
* Above those floors, BF16 5x5 stride1 with channels >=128 on SM100 or
  >=96 on SM107 -> TRAIL. Losses occur across output sizes, so a single
  larger-size promotion is not supported. SM100 cells
  024/041/057/150/154/217/230/231/237 span 1.62M..124.12M elements,
  warm 0.733..1.111/flushed 0.735..0.997. SM107 cells
  016/024/041/057/062/087/185/217/227/237 span 2.11M..124.12M elements,
  warm 0.594..0.902/flushed 0.594..0.887. The full mixed regions contain
  17/15 cells; their warm ranges are 0.733..2.039/0.594..4.771 and flushed
  ranges 0.735..1.887/0.594..4.907, respectively.
  The channel cutoffs interpolate broad regions: SM100 C96 cells 016/185
  win (warm 1.849/1.982, flushed 1.571/2.000), while C192 cell 217 loses;
  SM107 C64 cells 199/234 win (2.588/2.124, 2.582/2.132), while C96
  cells 016/185 lose. No narrower channel/size islands are fitted.

The exceptions deliberately include winning cells, rather than bounding
individual losses. Remaining cells lead: 132 on SM100 (minimum warm/flushed
1.103/1.056), 151 on SM107 (1.115/1.011). Across all 240 training cells,
explicit first-plan warm/flushed geomeans are 1.598/1.515 and 1.582/1.552;
these are training measurements, not automatic validation GO.
Unmeasured declarations and alternate configurations TRAIL.
The existing dense engine retains its historical position in the family hook.

Small-dense uses a separate public split generated with seed 2088001: 32
training geometries (64 FP16/BF16 cells), 12 hold-out geometries (24 cells)
and 16 validation geometries (32 cells), with disjoint geometry. All eight
bias/residual/ReLU suffixes occur. CPU operand seed is 2088002. Only training
fit the selector and thresholds; validation and hold-out are checks. Training
ran on SM100 (148 SMs) and SM107 (208 SMs), with the same captured GPU-time
method above. SM100 used existing clocks; SM107 read back locked graphics
and memory clocks. Ratios here are backend / selected explicit configuration,
not automatic-routing qualification. SM103 inherits SM100 without native runs.
SM90 remains supported explicitly and through autotuning, but always TRAILs.

The small-dense measured envelope is batch 1..8, Ci64..512 in multiples of 8,
Co4..160, H/W4..16, filters 1x1/3x3, strides 1/2 and equal spatial padding 0/1.
The dimension ranges interpolate the training grid; they do not claim every
Cartesian geometry was timed. Legal declarations outside this envelope and
all alternate knob configurations TRAIL. Let O = N*Ho*Wo*Co:

* The seed exclusion N>=4 and Co>=128 covers eight training cells. Four lose
  in both cache modes on each GPU; four win. Selected ratios span SM100
  warm 0.410..1.760 / flushed 0.429..1.667, SM107 0.486..1.616 / 0.525..1.814.
* Pointwise (1x1, stride1, pad0) O>65536 covers four cells, all losses:
  SM100 0.410..0.490 / 0.429..0.500, SM107 0.486..0.539 / 0.525..0.602.
  These are also excluded by the seed. The ceiling bounds interpolation.
* Other filters/strides with O>16384 cover six cells, all losses:
  SM100 0.545..0.977 / 0.563..0.833, SM107 0.614..0.905 / 0.571..0.846.
  Their outputs include 20160, 41600 and 59436 elements. The seed misses them.
* Pointwise selects 16 reduction lanes/vector4 below O32768 (14 cells, all
  wins: SM100 1.256..1.641 / 1.323..2.000; SM107 1.233..1.481 / 1.160..1.343).
  At/above O32768 it selects four lanes/vector8. Two independent geometries
  (four dtype cells) below the placement ceiling favor that schedule on both
  GPUs; one geometry trails under the seed exclusion. Larger losing cells
  still trail: selecting a faster native schedule does not justify promotion.
* For 3x3 O<=4096, tree reduction uses 16 lanes/vector8/four accumulators:
  12 cells all win (SM100 1.602..3.156 / 1.333..2.333; SM107
  1.528..3.069 / 1.370..4.489). Eight lanes/vector8 is the general fallback;
  on the 12 larger 3x3 cells, six lose on each GPU and the size ceiling
  excludes them. No dtype-specific or exact-shape islands are fitted.

The original rules promote 50/64 training cells on each GPU, including one
SM100 flushed tie, with minimum warm/flushed 1.102/1.000 (SM100) and
1.080/1.066 (SM107). All training Ci values are eight-aligned, so the measured
region check preserves those choices while trailing unmeasured alignments.

"""

from math import prod

from cudnn import data_type

from .depthwise_configs import choose, measured_placement
from .small_dense_configs import measured_placement as small_dense_measured_placement

LEAD = "lead"
TRAIL = "trail"


def _depthwise_size(facts):
    n, c, h, w = facts.image.dim
    output_elements = prod(facts.output.dim)
    r = facts.weight.dim[2]
    stride = facts.stride[0]
    if not (1 <= n <= 32 and 32 <= c <= 1152 and 7 <= h <= 379 and 7 <= w <= 634):
        return TRAIL
    if max(prod(facts.image.dim), output_elements) > 2**27 or not 0 <= facts.pre_padding[0] <= 2:
        return TRAIL
    sm100 = facts.device_cc in ((10, 0), (10, 3))
    output_floor = 2**20 if sm100 else (2**17 if r == 3 else 2**21)
    if output_elements < output_floor:
        return TRAIL
    if facts.image.data_type == data_type.BFLOAT16 and r == 5 and stride == 1 and c >= (128 if sm100 else 96):
        return TRAIL
    return LEAD


def _depthwise(engine_name, facts, config):
    if engine_name != "conv_depthwise":
        return None
    # Only the first legal candidate was timed; alternate plans remain available
    # after the backend block if that candidate fails to build.
    if not measured_placement(facts, config) or config != choose(facts)[0]:
        return TRAIL
    return _depthwise_size(facts)


def _small_dense(engine_name, facts, config):
    if engine_name != "conv_small_dense":
        return None
    # SM90 keeps explicit and autotuned candidates behind the backend block.
    if facts.device_cc == (9, 0):
        return TRAIL
    # Only the measured schedule may lead. A legal fallback after its decline
    # remains available for explicit replay and tuning behind the backend.
    if not small_dense_measured_placement(facts, config):
        return TRAIL
    n, _, _, _ = facts.image.dim
    co = facts.output.dim[1]
    if n >= 4 and co >= 128:
        return TRAIL
    output_elements = prod(facts.output.dim)
    r = facts.weight.dim[2]
    pointwise = r == 1 and facts.stride == (1, 1) and facts.pre_padding == (0, 0)
    leading = output_elements <= (65536 if pointwise else 16384)
    return LEAD if leading else TRAIL


# Each rule accepts (engine_name, Conv2dFacts, Config) and returns a
# placement or None outside its measured domain. First applicable rule wins.
RULES = (_depthwise, _small_dense)


def position(engine_name, facts, config):
    for rule in RULES:
        verdict = rule(engine_name, facts, config)
        if verdict is not None:
            if verdict not in (LEAD, TRAIL):
                raise ValueError(f"invalid convolution placement {verdict!r}")
            return verdict
    return TRAIL
