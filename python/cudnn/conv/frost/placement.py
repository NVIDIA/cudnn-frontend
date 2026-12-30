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
not automatic-routing qualification. SM90 and unqualified SM103 remain supported
explicitly and through autotuning, but always TRAIL.

The small-dense measured envelope is batch 1..8, Ci64..512 in multiples of 8,
Co4..160, H/W4..16, filters 1x1/3x3, strides 1/2 and equal spatial padding 0/1.
The dimension ranges interpolate the training grid; they do not claim every
Cartesian geometry was timed. Legal declarations outside this envelope and
all alternate knob configurations TRAIL. Let O = Ho*Wo*Co, excluding batch.
The original total-output thresholds are conservatively evaluated at the
maximum supported batch of eight, for both selection and placement. Thus
adding unrelated samples cannot change a sample's numerical schedule:

* Co>=128 always TRAILs, extending the original large-batch exclusion to all
  batches. Pointwise (1x1, stride1, pad0) O>8192 and other O>2048 also TRAIL.
* Pointwise selects 16 reduction lanes/vector4 below O4096. The 12 promoted
  training cells span SM100 warm 1.256..1.641 / flushed 1.323..2.000 and
  SM107 1.233..1.431 / 1.160..1.343. At/above O4096 it selects four
  lanes/vector8: two promoted cells span SM100 1.390..1.423 / 1.000..1.002
  and SM107 1.276..1.350 / 1.069..1.136.
* For 3x3 O<=512, tree reduction uses 16 lanes/vector8/four accumulators.
  Eight promoted cells span SM100 1.788..3.156 / 1.667..2.333 and
  SM107 1.712..3.069 / 1.525..4.489. Eight lanes/vector8 is the fallback;
  four promoted 3x3 cells above O512 span SM100 1.527..1.790 / 1.167..1.333
  and SM107 1.436..1.768 / 1.354..1.498. Its 14 promoted nonpointwise 1x1
  cells span SM100 1.357..4.583 / 1.333..3.333 and SM107
  1.111..4.280 / 1.066..4.403. No dtype or exact-shape islands are fitted.

Replaying only the training records promotes 40/64 cells on each GPU, with
no losses and one SM100 flushed tie. Automatic training warm/flushed geomeans
are 1.420/1.320 (SM100) and 1.356/1.334 (SM107). These are training estimates,
not held-out GO. Unmeasured alignments remain behind the backend.


Low-channel rules use training seed 208811 (64 cells per SM100/SM107), with
independent validation/hold-out seeds 208812/208813 (32 cells each). Training
stratifies Ci4/8/16/32, filters 3/7, strides 1/2 and small/large images,
with both FP16/BF16 and equal plain/bias/ReLU/bias+ReLU coverage. The measured
sampled envelope is N1..8, H/W48..288, Ci4..32 (4-aligned), Co16..64
(16-aligned), padding 0/1. Timing follows the captured warm/flushed protocol above.
Ranking and promotion project this envelope onto per-sample geometry: the
short-grid cutoff uses Ho*Wo, and no batch-size cutoff changes promotion.
Batch-dependent address and grid safety checks still apply. This preserves
the selected reduction algorithm when batch neighbors change; it does not
claim timing measurements for every admitted batch size.
Only the first fitted legal candidate can lead; alternate/unmeasured cases trail.

* Ci>16 -> TRAIL on both GPUs: the 16-cell upper band includes losses on
  small and large images. Cells 050/051 (224x288), 056/057 (64x112), and
  060/061 (96x96) span warm 0.608..0.801/flushed 0.500..0.693 on SM100 and
  warm 0.485..0.783/flushed 0.337..0.703 on SM107. The whole band spans
  warm 0.608..6.930/flushed 0.500..5.429 and 0.485..5.778/0.337..4.802,
  respectively. The broad exclusion retains winning cells too.
* Before the per-sample projection, the remaining 48/64 cells led on each GPU. Their first-plan minimum
  warm/flushed ratios are 1.007/0.998 on SM100 and 1.045/0.953 on SM107.
  Training estimated automatic-routing geomeans are 1.338/1.367 and
  1.388/1.385 respectively; these historical training estimates do not qualify
  the projected policy. Validation/hold-out must be rerun without refitting.
* SM103 is not natively qualified and always TRAILs. It retains the same
  legal configuration proposals for explicit replay and autotuning.

"""

from math import prod

from cudnn import data_type

from .depthwise_configs import choose, measured_placement
from .small_dense_configs import measured_placement as small_dense_measured_placement


from .low_channel_configs import choose as choose_low_channel, measured_placement as low_channel_measured_placement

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
    # SM90 and unqualified SM103 retain candidates behind the backend block.
    if facts.device_cc in ((9, 0), (10, 3)):
        return TRAIL
    # Only the measured schedule may lead. A legal fallback after its decline
    # remains available for explicit replay and tuning behind the backend.
    if not small_dense_measured_placement(facts, config):
        return TRAIL
    co = facts.output.dim[1]
    if co >= 128:
        return TRAIL
    output_elements = prod(facts.output.dim[1:])
    r = facts.weight.dim[2]
    pointwise = r == 1 and facts.stride == (1, 1) and facts.pre_padding == (0, 0)
    leading = output_elements <= (8192 if pointwise else 2048)
    return LEAD if leading else TRAIL


def _low_channel(engine_name, facts, config):
    if engine_name != "conv_low_channel":
        return None
    if not low_channel_measured_placement(facts, config) or config != choose_low_channel(facts)[0]:
        return TRAIL
    # The upper channel band has mixed wins at both small and large spatial
    # extents. Keep the entire band behind the backend, including its wins.
    return LEAD if facts.image.dim[1] <= 16 else TRAIL


# Each rule accepts (engine_name, Conv2dFacts, Config) and returns a
# placement or None outside its measured domain. First applicable rule wins.
RULES = (_depthwise, _small_dense, _low_channel)


def position(engine_name, facts, config):
    for rule in RULES:
        verdict = rule(engine_name, facts, config)
        if verdict is not None:
            if verdict not in (LEAD, TRAIL):
                raise ValueError(f"invalid convolution placement {verdict!r}")
            return verdict
    return TRAIL
