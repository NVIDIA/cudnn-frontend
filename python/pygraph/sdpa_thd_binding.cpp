// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Binding for existing explicit-pointer half and per-tensor FP8 THD hosts. This changes no kernel
// ABI: a fresh positional frame goes to the same retained tvm-ffi Function. The
// native pack's observed storage/device and effective geometry are kept separate.
#include "variant_pack.h"
#include "sdpa_mxfp8_binding.h"
#include "sdpa_memset_d32.h"
#include <memory>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <string>
#include <vector>

#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace py = nanobind;

namespace cudnn_frontend {
namespace python_bindings {
namespace {

[[noreturn]] void
invalid(const std::string &message) {
    throw py::value_error(("cudnn.sdpa: " + message).c_str());
}

int64_t
multiply(int64_t a, int64_t b) {
    if (a < 0 || b < 0 || (b != 0 && a > std::numeric_limits<int64_t>::max() / b)) {
        invalid("operand geometry must be nonnegative and fit in int64");
    }
    return a * b;
}

int64_t
add(int64_t a, int64_t b) {
    if (a < 0 || b < 0 || a > std::numeric_limits<int64_t>::max() - b) {
        invalid("operand geometry must be nonnegative and fit in int64");
    }
    return a + b;
}

int64_t
numel(const NativeOperandView &f) {
    int64_t n = 1;
    for (int64_t extent : f.shape) n = multiply(n, extent);
    return n;
}

int64_t
stride(const NativeOperandView &f, size_t dim) {
    if (f.stride.size() != 0) {
        if (f.stride.size() != f.shape.size()) invalid("operand shape and stride must have the same rank");
        return f.stride[dim];
    }
    int64_t result = 1;
    for (size_t i = dim + 1; i < f.shape.size(); ++i) result = multiply(result, f.shape[i]);
    return result;
}

bool
contiguous(const NativeOperandView &f) {
    if (f.stride.empty()) return true;
    int64_t expected = 1;
    for (size_t i = f.shape.size(); i-- > 0;) {
        if (f.shape[i] != 1 && stride(f, i) != expected) return false;
        expected = multiply(expected, f.shape[i]);
    }
    return true;
}

int64_t
span(const NativeOperandView &f) {
    // Same conversion as VariantPackNative::_facts_as: the producer guarantees
    // BYTES, while capacity is measured in the effective declared element width.
    const int64_t width = std::max<int64_t>(1, (static_cast<int64_t>(f.dtype.bits) + 7) / 8);
    return f.observed_bytes < 0 ? -1 : f.observed_bytes / width;
}

bool
dtype_is(const NativeOperandView &f, int code, int bits) {
    return f.dtype.code == code && f.dtype.bits == bits && f.dtype.lanes == 1;
}

// Fixed role order shared by graph and standalone observation. -1 in an index
// table means an absent optional role; unfilled required roles fail below.
enum Role : size_t {
    Q,
    K,
    V,
    O,
    QLens,
    KVLens,
    LSE,
    Sinks,
    KTable,
    VTable,
    ScoreMax,
    ScoreSumExp,
    DescaleQ,
    DescaleK,
    DescaleV,
    ScaleO,
    AmaxO,
    DescaleS,
    ScaleS,
    SfQ,
    SfK,
    SfV,
    NumRoles
};
constexpr size_t PerTensorNumRoles                 = SfQ;
constexpr size_t HalfNumRoles                      = DescaleQ;
constexpr std::array<const char *, NumRoles> names = {"q",
                                                      "k",
                                                      "v",
                                                      "o",
                                                      "q_lens",
                                                      "kv_lens",
                                                      "lse_tensor",
                                                      "sinks",
                                                      "paged_attention_k_table",
                                                      "paged_attention_v_table",
                                                      "score_max",
                                                      "score_sum_exp",
                                                      "descale_q",
                                                      "descale_k",
                                                      "descale_v",
                                                      "scale_o",
                                                      "amax_o",
                                                      "descale_s",
                                                      "scale_s",
                                                      "sf_q",
                                                      "sf_k",
                                                      "sf_v"};

struct Geometry {
    int64_t token, head, element, row;
};

// Host signatures may place these arguments at different positions. Resolve
// their immutable names once; each invocation addresses the frame by slot.
enum HostSlot : size_t {
    QPtr,
    KPtr,
    VPtr,
    OPtr,
    QStrides,
    KStrides,
    VStrides,
    OStrides,
    QLensPtr,
    KVLensPtr,
    LSEPtr,
    LSEExtent,
    ProblemSize,
    SinksPtr,
    MetaPtr,
    ODescPtr,
    Stream,
    ScaleSoftmaxLog2,
    ThdUnits,
    KTablePtr,
    VTablePtr,
    TableStrides,
    NumPages,
    OPartialPtr,
    LSEPartialPtr,
    PartialOStrides,
    ScoreMaxPtr,
    ScoreSumExpPtr,
    GatePtr,
    GateStrides,
    OriginPtrs,
    OriginCaps,
    NumHostSlots
};
constexpr std::array<const char *, NumHostSlots> host_slot_names = {"q_ptr",
                                                                    "k_ptr",
                                                                    "v_ptr",
                                                                    "o_ptr",
                                                                    "q_strides",
                                                                    "k_strides",
                                                                    "v_strides",
                                                                    "o_strides",
                                                                    "thd_q_lens_ptr",
                                                                    "thd_kv_lens_ptr",
                                                                    "lse_ptr",
                                                                    "lse_ext",
                                                                    "problem_size",
                                                                    "sinks_ptr",
                                                                    "meta_ptr",
                                                                    "o_desc_ptr",
                                                                    "stream",
                                                                    "scale_softmax_log2",
                                                                    "n_thd_units",
                                                                    "block_table_ptr",
                                                                    "block_table_v_ptr",
                                                                    "table_strides",
                                                                    "n_pages",
                                                                    "o_partial_ptr",
                                                                    "lse_partial_ptr",
                                                                    "partial_o_strides",
                                                                    "score_max_ptr",
                                                                    "score_sum_exp_ptr",
                                                                    "gate_ptr",
                                                                    "gate_strides",
                                                                    "thd_origin_ptrs",
                                                                    "thd_origin_caps"};
constexpr std::array<HostSlot, 4> pointer_slots                  = {QPtr, KPtr, VPtr, OPtr};
// K/V side-scale host slots, in the order of sf_index_.
constexpr std::array<const char *, 4> sf_slot_names = {"sf_k_ptr", "sf_v_ptr", "sf_k_strides", "sf_v_strides"};
// The batch-invariant class's per-row key mask host slots, in the order of key_mask_index_.
constexpr std::array<const char *, 2> key_mask_slot_names = {"key_mask_ptr", "key_mask_strides"};
constexpr std::array<HostSlot, 4> stride_slots            = {QStrides, KStrides, VStrides, OStrides};

struct BoundLaunch {
    py::object frame;
    int64_t identity = 0, amax = 0, padded_lse = 0;
    // The launch runs the plan's unsplit sibling (set_unsplit_sibling): nothing was bound here.
    bool sibling = false;
};

class SdpaThdBinder {
   public:
    explicit SdpaThdBinder(const py::object &spec)
        : fn_(spec.attr("fn")), owner_(spec.attr("owner")), template_(py::tuple(py::object(spec.attr("template")))) {
        // Metadata-only callers predating ordered execution may omit scratch.
        // Such a binder can still bind frames, but cannot bypass plan guards.
        scratch_bytes_   = py::hasattr(spec, "scratch_bytes") ? integer(spec, "scratch_bytes") : -1;
        lse_padded_      = py::cast<bool>(spec.attr("lse_padded"));
        py::object quant = py::none();
        if (py::hasattr(spec, "quant")) quant = spec.attr("quant");
        quantized_ = !quant.is_none();
        if (quantized_) {
            if ((py::len(py::object(quant.attr("sf_sizes"))) != 0 &&
                 py::len(py::object(quant.attr("sf_sizes"))) != 3) ||
                !quant.attr("block_output").is_none() ||
                (py::cast<bool>(spec.attr("paged")) && py::len(py::object(quant.attr("sf_sizes"))) != 0) ||
                (py::hasattr(spec, "split_workspace") && !spec.attr("split_workspace").is_none()))
                invalid(
                    "native THD quantized binding requires unsplit scalar output; paged KV requires per-tensor scales");
            if (py::len(py::object(quant.attr("sf_sizes")))) mx_scales_ = std::make_unique<SdpaMxScaleBinding>(spec);
            quant_offset_ = py::cast<int64_t>(quant.attr("scratch_offset"));
            add(quant_offset_, 8);
            has_amax_    = py::cast<bool>(quant.attr("has_amax"));
            auto buffers = py::module_::import_("cudnn.frost.buffers");
            fill_word_   = buffers.attr("fill_word_async");
            zero_word_   = buffers.attr("memset_zero_async");
        }
        paged_     = py::cast<bool>(spec.attr("paged"));
        paged_hnd_ = paged_ && py::cast<bool>(spec.attr("paged_hnd"));
        paged_v_hnd_ =
            paged_ && (py::hasattr(spec, "paged_v_hnd") ? py::cast<bool>(spec.attr("paged_v_hnd")) : paged_hnd_);
        page_size_ = paged_ ? integer(spec, "page_size") : 0;
        if (paged_ && page_size_ <= 0) invalid("page_size must be positive for a paged plan");
        // K / V side scales, bound per call: NVFP4 (K / V bind as packed bytes, two values each, plus E4M3 block
        // scales) or per-(token, KV head) FP32 scales over FP8 K / V. Paged: the kernel addresses them through the page
        // table; ragged: through K's and V's token origins.
        kv_pack_     = py::hasattr(spec, "nvfp4_kv") && py::cast<bool>(spec.attr("nvfp4_kv")) ? 2 : 1;
        side_scales_ = kv_pack_ == 2 || (py::hasattr(spec, "kv_scale_th") && py::cast<bool>(spec.attr("kv_scale_th")));
        if (side_scales_ && quantized_) invalid("THD K/V side scales bind a half plan");
        // The per-row key mask (padded (B, 1, S_q_max, W) int32 words), bound per call like the side scales.
        key_mask_     = py::hasattr(spec, "has_key_mask") && py::cast<bool>(spec.attr("has_key_mask"));
        device_scale_ = py::hasattr(spec, "has_device_scale") && py::cast<bool>(spec.attr("has_device_scale"));
        if (device_scale_ && quantized_) invalid("a device attn_scale binds a half plan");
        if (key_mask_ && quantized_) invalid("a THD key mask binds a half plan");
        fixed_batch_         = py::hasattr(spec, "fixed_batch") && py::cast<bool>(spec.attr("fixed_batch"));
        workspace_alignment_ = py::hasattr(spec, "workspace_alignment") ? integer(spec, "workspace_alignment") : 16;
        if (workspace_alignment_ < 16 || (workspace_alignment_ & (workspace_alignment_ - 1)))
            invalid("native THD workspace alignment must be a power of two of at least 16 bytes");
        b_          = integer(spec, "b");
        qh_         = integer(spec, "qh");
        kh_         = integer(spec, "kh");
        device_     = integer(spec, "device_index");
        lens_form_  = integer(spec, "lens_form");
        off_o_desc_ = integer(spec, "off_o_desc");
        cga_tile_m_ = integer(spec, "cga_tile_m");
        total_q_    = optional_integer(spec, "total_q");
        total_kv_   = optional_integer(spec, "total_kv");
        has_lse_    = py::cast<bool>(spec.attr("has_lse"));
        has_sink_   = py::cast<bool>(spec.attr("has_sink"));
        // Score side outputs share the Stats operand's declared layout; ``has_lse`` then names that layout reference
        // (the Stats tensor, or the first score tensor when the graph has no Stats).
        has_score_max_     = py::hasattr(spec, "has_score_max") && py::cast<bool>(spec.attr("has_score_max"));
        has_score_sum_exp_ = py::hasattr(spec, "has_score_sum_exp") && py::cast<bool>(spec.attr("has_score_sum_exp"));
        if ((has_score_max_ || has_score_sum_exp_) && (!py::cast<bool>(spec.attr("has_lse")) || lse_padded_))
            invalid("score outputs need an unpadded Stats-layout reference operand");
        lse_head_major_  = py::cast<bool>(spec.attr("lse_head_major"));
        lse_head_stride_ = integer(spec, "lse_head_stride");
        lse_stride_override_ =
            py::hasattr(spec, "lse_stride_override") && py::cast<bool>(spec.attr("lse_stride_override"));
        live_sq_max_ = py::hasattr(spec, "s_q_max") ? optional_integer(spec, "s_q_max") : -1;
        if (b_ <= 0 || qh_ <= 0 || kh_ <= 0 || device_ < 0 || lens_form_ < 0 || lens_form_ > 3 || off_o_desc_ < 0 ||
            lse_head_stride_ < 0 || cga_tile_m_ <= 0)
            invalid("invalid native THD plan geometry");
        if (has_lse_ && lse_padded_) {
            sq_max_       = integer(spec, "s_q_max");
            lse_strides_  = py::cast<std::array<int64_t, 3>>(spec.attr("lse_stride"));
            lse_elements_ = multiply(multiply(b_, qh_), sq_max_);
            lse_span_     = lse_elements_ ? 1 : 0;
            const std::array<int64_t, 3> shape{b_, qh_, sq_max_};
            for (size_t i = 0; i < shape.size(); ++i) {
                if (lse_strides_[i] < 0) invalid("padded Stats strides must be nonnegative");
                if (lse_elements_) lse_span_ = add(lse_span_, multiply(shape[i] - 1, lse_strides_[i]));
            }
            multiply(lse_span_, 4);
            lse_fill_plan_ = spec.attr("lse_fill_plan");
            if (lse_fill_plan_.is_none()) invalid("padded Stats strides must not overlap");
            seed_stats_ = py::module_::import_("cudnn.frost.buffers").attr("apply_fill_plan");
            neg_inf_    = spec.attr("neg_inf");
        }
        if (py::hasattr(spec, "split_workspace") && !spec.attr("split_workspace").is_none()) {
            const auto split = py::cast<std::vector<int64_t>>(spec.attr("split_workspace"));
            if (split.size() != 4 && split.size() != 5) invalid("invalid prepared packed split geometry");
            splits_          = split[0];
            split_capacity_  = split[1];
            off_partial_o_   = split[2];
            off_partial_lse_ = split[3];
            // A fifth field: the partial token budget of a device-chosen split count (splits_ is then its maximum).
            split_rows_            = split.size() == 5 ? split[4] : 0;
            pointer_split_         = py::hasattr(spec, "pointer_split") && py::cast<bool>(spec.attr("pointer_split"));
            const int64_t split_dq = integer(spec, "d_qk"), split_dv = integer(spec, "d_v");
            const bool d64_split = cga_tile_m_ == 128 && split_dq == 64 && split_dv == 64;
            const bool d128_split =
                cga_tile_m_ == 128 && split_dv == 128 && (split_dq == 128 || (!paged_ && split_dq == 192));
            const bool d256_split = cga_tile_m_ == 256 && split_dq == 256 && split_dv == 256;
            const bool d576_split = cga_tile_m_ == 128 && split_dq == 576 && split_dv == 512;
            // SM90 three-WG paged split: 64-row tiles, any admitted head pair through D512; the combine folds sinks.
            const bool sm90_split = cga_tile_m_ == 64 && paged_ && split_dq <= 512 && split_dv <= 512;
            // Pointer-host paged splits (SM120 general tile): half head pairs through D256, no tensor maps; the combine
            // folds sinks.
            const bool pointer_split =
                pointer_split_ && paged_ && split_rows_ == 0 && split_dq <= 256 && split_dv <= 256;
            if ((has_sink_ &&
                 !(d576_split || sm90_split || pointer_split || (paged_ && d128_split && split_dq == 128))) ||
                splits_ <= 1 || split_capacity_ <= 0 || split_capacity_ > INT32_MAX || off_partial_o_ < 0 ||
                off_partial_lse_ < 0 || off_partial_o_ % 16 || off_partial_lse_ % 16 || split_rows_ < 0 ||
                split_rows_ > INT32_MAX ||
                !(d64_split || d128_split || d256_split || d576_split || sm90_split || pointer_split))
                invalid("invalid prepared packed split geometry");
            const int64_t partial_rows = multiply(split_rows_ ? split_rows_ : multiply(splits_, split_capacity_), qh_);
            // A device-chosen count also keeps one count word after the partial Stats.
            const int64_t count_bytes = split_rows_ ? 16 : 0;
            // A pointer host reserves no per-sequence descriptors ahead of its partials.
            const int64_t descriptor_bytes = pointer_split ? 0 : multiply(add(b_, 3), 128);
            if (off_partial_o_ < add(off_o_desc_, descriptor_bytes) ||
                off_partial_lse_ < add(off_partial_o_, multiply(partial_rows, multiply(split_dv, 4))) ||
                integer(spec, "scratch_bytes") < add(add(off_partial_lse_, multiply(partial_rows, 4)), count_bytes))
                invalid("packed split workspace regions overlap or exceed the reservation");
        }
        auto expect = py::cast<py::dict>(spec.attr("expect"));
        auto decl   = py::cast<py::dict>(spec.attr("decl"));
        // Plain sdpa may retain half Q/O while the compiled kernel reads FP8 K/V.
        // Cache each port's declared type; runtime binding still checks it exactly.
        for (size_t i = Q; i <= O; ++i) {
            const auto dtype     = py::cast<std::string>(expect[names[i]]);
            const bool fp8       = dtype == "float8_e4m3fn" || dtype == "float8_e5m2";
            const bool packed_kv = kv_pack_ == 2 && (i == K || i == V);
            if (packed_kv ? dtype != "uint8"
                          : ((quantized_ && i != O) ? !fp8
                                                    : (dtype != "float16" && dtype != "bfloat16" &&
                                                       !(fp8 && (quantized_ || i == K || i == V)))))
                invalid("native THD binding has an unsupported operand dtype");
            dtype_code_[i]       = packed_kv ? kDLUInt
                                   : fp8     ? (dtype == "float8_e4m3fn" ? kDLFloat8_e4m3fn : kDLFloat8_e5m2)
                                             : (dtype == "float16" ? kDLFloat : kDLBfloat);
            dtype_bits_[i]       = fp8 || packed_kv ? 8 : 16;
            declarations_[i]     = py::cast<std::array<int64_t, 6>>(decl[names[i]]);
            const auto &geometry = declarations_[i];
            if (geometry[0] <= 0 || geometry[1] <= 0 || geometry[2] <= 0 || geometry[3] <= 0 || geometry[4] != 1)
                invalid("invalid native THD operand declaration");
        }
        // The kernel's epilogue gate (O := O * sigmoid(G)) on a THD plan: the f16/bf16 d256 prefills -- the Rubin
        // sibling over dense K/V and the shared SM100 body over PAGED pools (the serving EXTEND form, with or without
        // PackGQA) -- are the THD bodies with the gate seams, and both map G through the same packed [1, T, H, D] form
        // as Q / O.  G is a PER-CALL operand outside the fixed role pack (the gate's pack index arrives as its own
        // argument, -1 = no gate), bound like Q / O: declared (token, head, elem) strides, Q's dtype, a 16-byte-aligned
        // base, and a capacity that covers every packed Q token.  A split keeps refusing the gate (the partials bypass
        // the gated epilogue). The dense binder's gate block is the twin.
        has_gate_ = py::hasattr(spec, "gate_expect") && !spec.attr("gate_expect").is_none();
        if (has_gate_) {
            const auto dtype   = py::cast<std::string>(spec.attr("gate_expect"));
            const int64_t g_dq = integer(spec, "d_qk"), g_dv = integer(spec, "d_v");
            if ((dtype != "float16" && dtype != "bfloat16") || dtype != py::cast<std::string>(expect["q"]) ||
                quantized_ || splits_ != 1 || g_dq != 256 || g_dv != 256)
                invalid(
                    "native THD epilogue gate requires an unsplit half D256 plan (dense K/V or paged pools) with the "
                    "gate "
                    "in Q's dtype");
            gate_code_ = dtype == "float16" ? kDLFloat : kDLBfloat;
            if (!decl.contains("gate")) invalid("native THD epilogue gate plan declares no gate geometry");
            gate_decl_ = py::cast<std::array<int64_t, 6>>(decl["gate"]);
            if (gate_decl_[0] != qh_ || gate_decl_[1] != g_dv || gate_decl_[2] <= 0 || gate_decl_[3] <= 0 ||
                gate_decl_[4] != 1)
                invalid("invalid native THD gate declaration");
        }
        auto order = py::cast<std::vector<std::string>>(spec.attr("order"));
        if (py::hasattr(spec, "origin_specs") && !spec.attr("origin_specs").is_none()) {
            // Pointer-origin hosts use each port's physical extent directly;
            // they do not reserve per-sequence tensor-map descriptors.
            const bool nonpaged_fp8_origin_caps =
                quantized_ && !paged_ && std::find(order.begin(), order.end(), "thd_origin_caps") != order.end();
            const bool d64_split = !quantized_ && cga_tile_m_ == 128 && integer(spec, "d_qk") == 64 &&
                                   integer(spec, "d_v") == 64 && splits_ > 1;
            const bool d128_split = !quantized_ && cga_tile_m_ == 128 && integer(spec, "d_qk") == 128 &&
                                    integer(spec, "d_v") == 128 && splits_ > 1;
            const bool d192_split = !quantized_ && !paged_ && cga_tile_m_ == 128 && integer(spec, "d_qk") == 192 &&
                                    integer(spec, "d_v") == 128 && splits_ > 1;
            const bool d256_split = !quantized_ && cga_tile_m_ == 256 && integer(spec, "d_qk") == 256 &&
                                    integer(spec, "d_v") == 256 && splits_ > 1;
            const bool d576_split = !quantized_ && cga_tile_m_ == 128 && integer(spec, "d_qk") == 576 &&
                                    integer(spec, "d_v") == 512 && splits_ > 1;
            const bool sm90_split = !quantized_ && paged_ && cga_tile_m_ == 64 && splits_ > 1;
            if ((quantized_ && !nonpaged_fp8_origin_caps && mx_scales_ && paged_) ||
                (splits_ != 1 && !d64_split && !d128_split && !d192_split && !d256_split && !d576_split &&
                 !sm90_split && !pointer_split_) ||
                has_gate_)
                invalid(
                    "physical THD origins require ungated half unsplit/D64/D128 split/nonpaged D192 split/D256 "
                    "split/native D576 split/SM90 paged "
                    "split or unsplit "
                    "per-tensor FP8/nonpaged MXFP8 map or FP8/MXFP8 per-port-capacity pointer-origin plans");
            auto specs = py::cast<py::tuple>(spec.attr("origin_specs"));
            if (specs.size() != 5) invalid("physical THD origins require five ports");
            if (!pointer_split_ && (d64_split || d128_split || d192_split || d256_split || d576_split)) {
                if ((d64_split || d128_split || d192_split) && specs[static_cast<size_t>(Q)].is_none())
                    invalid("physical D64/D128/D192 split plans require Q offsets");
                // Origin maps/rows precede compact partials in the same caller workspace.
                const int64_t origin_bytes =
                    add(multiply(add(b_, 1), 512), multiply(add(multiply(b_, 40), 127) / 128, 128));
                if (off_partial_o_ < add(off_o_desc_, origin_bytes))
                    invalid("packed split partials overlap the physical-origin reservation");
            }
            if (quantized_ && !nonpaged_fp8_origin_caps) {
                const int64_t origin_bytes =
                    add(multiply(add(b_, 1), 512), multiply(add(multiply(b_, 40), 127) / 128, 128));
                if (quant_offset_ < add(off_o_desc_, origin_bytes))
                    invalid("quantized scratch overlaps physical THD descriptors");
            }
            has_origins_ = true;
            for (size_t i = 0; i < 5; ++i) {
                if (!specs[i].is_none()) {
                    if (paged_ && (i == K || i == V))
                        invalid("paged K/V origins are described by the page tables, not THD offsets");
                    auto entry = py::cast<std::array<int64_t, 4>>(specs[i]);
                    if (entry[0] != static_cast<int64_t>(i) || entry[1] <= 0 || entry[2] <= 0 || entry[2] % entry[1] ||
                        (entry[3] != 32 && entry[3] != 64))
                        invalid("invalid physical THD origin declaration");
                    origin_bits_[i] = entry[3];
                }
            }
        }
        if (order.size() != template_.size()) invalid("native THD host argument template has the wrong size");
        // FP8 K/V descale_v: an O multiplier the kernel reads per call; a None template slot means it is compiled out.
        if (auto found = std::find(order.begin(), order.end(), "o_scale");
            found != order.end() && !template_[static_cast<size_t>(found - order.begin())].is_none())
            o_scale_index_ = static_cast<size_t>(found - order.begin());
        for (size_t i = 0; i < sf_slot_names.size(); ++i) {
            auto found = std::find(order.begin(), order.end(), sf_slot_names[i]);
            if (side_scales_ && found == order.end()) invalid("a K/V side-scale plan's host has no scale slots");
            sf_index_[i] = found == order.end() ? SIZE_MAX : static_cast<size_t>(found - order.begin());
        }
        for (size_t i = 0; i < key_mask_slot_names.size(); ++i) {
            auto found = std::find(order.begin(), order.end(), key_mask_slot_names[i]);
            if (key_mask_ && found == order.end()) invalid("a key-mask plan's host has no key_mask slots");
            key_mask_index_[i] = found == order.end() ? SIZE_MAX : static_cast<size_t>(found - order.begin());
        }
        // A device-resident attn_scale: the FP32 scalar's address, written per call into attn_scale_ptr.
        if (auto found = std::find(order.begin(), order.end(), "attn_scale_ptr"); found != order.end())
            attn_scale_index_ = static_cast<size_t>(found - order.begin());
        if (device_scale_ && attn_scale_index_ == SIZE_MAX)
            invalid("a device attn_scale plan's host has no attn_scale_ptr");
        // The batch-invariant D256 prefill's merged-O scratch, at this workspace offset, bound in o_partial_ptr. Its
        // leading bi_om_lock_words Int32 slot locks are zeroed on the launch stream before every launch.
        bi_om_offset_     = py::hasattr(spec, "bi_om_offset") ? integer(spec, "bi_om_offset") : -1;
        bi_om_lock_words_ = py::hasattr(spec, "bi_om_lock_words") ? integer(spec, "bi_om_lock_words") : 0;
        if (bi_om_offset_ >= 0 &&
            (splits_ > 1 || bi_om_offset_ % 16 || bi_om_offset_ < add(off_o_desc_, multiply(add(b_, 3), 128)) ||
             (scratch_bytes_ >= 0 && bi_om_offset_ >= scratch_bytes_)))
            invalid("a merged-O scratch needs an unsplit plan and a region after the THD metadata");
        if (bi_om_offset_ >= 0
                ? (bi_om_lock_words_ <= 0 ||
                   (scratch_bytes_ >= 0 && add(bi_om_offset_, multiply(bi_om_lock_words_, 4)) >= scratch_bytes_))
                : bi_om_lock_words_ != 0)
            invalid("a merged-O scratch needs its slot locks inside it");
        for (size_t slot = 0; slot < NumHostSlots; ++slot) {
            if (slot == OriginPtrs && !has_origins_) continue;
            if (slot == OriginCaps) {
                // Optional: only a host that declares it (the SM90 D512 tile, which clamps origins and clips its port
                // views to each port's own buffer) receives the per-port token capacities. The tq / tkv bounds
                // below are live-token bounds (max_total_seq_len_*), not the physical spans of gapped buffers.
                auto found = std::find(order.begin(), order.end(), host_slot_names[slot]);
                if (!has_origins_ || found == order.end()) continue;
                has_origin_caps_ = true;
                index_[slot]     = static_cast<size_t>(found - order.begin());
                continue;
            }
            // Nonpaged hosts (including SM120) need not expose paged ABI slots.
            if (!paged_ && slot >= KTablePtr && slot <= NumPages) continue;
            if (splits_ == 1 && slot >= OPartialPtr && slot <= PartialOStrides &&
                !(slot == OPartialPtr && bi_om_offset_ >= 0))
                continue;
            if ((slot == ScoreMaxPtr && !has_score_max_) || (slot == ScoreSumExpPtr && !has_score_sum_exp_)) continue;
            // Only a gated plan addresses the gate slots (an ungated gate-capable host keeps the template's None
            // there).
            if (!has_gate_ && (slot == GatePtr || slot == GateStrides)) continue;
            auto found = std::find(order.begin(), order.end(), host_slot_names[slot]);
            if (slot == ScaleSoftmaxLog2 && found == order.end())
                found = std::find(order.begin(), order.end(), "scale_softmax");
            if (found == order.end()) invalid(std::string("native THD host has no argument ") + host_slot_names[slot]);
            index_[slot] = static_cast<size_t>(found - order.begin());
        }
        if (paged_) {
            const auto found = std::find(order.begin(), order.end(), "table_v_strides");
            if (quantized_ && found == order.end())
                invalid("native paged THD FP8 host has no independent V table strides");
            has_v_table_strides_ = found != order.end();
            if (has_v_table_strides_) table_v_strides_index_ = static_cast<size_t>(found - order.begin());
        }
        if (quantized_) {
            for (size_t role = mx_scales_ ? AmaxO : DescaleQ; role <= last_scalar_role(); ++role) {
                const auto name  = std::string(names[role]) + "_ptr";
                const auto found = std::find(order.begin(), order.end(), name);
                if (found == order.end()) invalid("native THD FP8 host has no argument " + name);
                quant_indices_[role - DescaleQ] = static_cast<size_t>(found - order.begin());
            }
        }
        units_ = py::cast<int64_t>(template_[index_[ThdUnits]]);
        if (units_ <= 0) invalid("native THD launch bound must be positive");
        if (py::hasattr(spec, "wave_policy") && !spec.attr("wave_policy").is_none()) {
            const auto policy = py::cast<std::array<int64_t, 3>>(spec.attr("wave_policy"));
            wave_envelope_    = policy[0];
            resident_units_   = policy[1];
            if (wave_envelope_ <= 0 || resident_units_ <= 0 || policy[2] <= 1)
                invalid("invalid native THD initial-wave policy");
            initial_wave_limit_ = multiply(resident_units_, policy[2]);
        }
        unit_rows_  = cga_tile_m_;
        unit_heads_ = qh_;
        // A whole GQA group the tile does not divide: each unit covers fewer tokens than cga_tile_m / G.
        if (py::hasattr(spec, "unit_geometry") && !spec.attr("unit_geometry").is_none()) {
            const auto unit = py::cast<std::array<int64_t, 2>>(spec.attr("unit_geometry"));
            if (unit[0] <= 0 || unit[1] <= 0 || qh_ % unit[1] || unit[1] % kh_)
                invalid("invalid native THD unit geometry");
            unit_rows_  = unit[0];
            unit_heads_ = unit[1];
        }
        if (py::hasattr(spec, "wave_geometry") && !spec.attr("wave_geometry").is_none()) {
            const auto geometry = py::cast<std::array<int64_t, 3>>(spec.attr("wave_geometry"));
            const int64_t rows = geometry[0], heads = geometry[1], limit = geometry[2];
            if (!initial_wave_limit_ || rows <= 0 || heads <= 0 || qh_ % heads || heads % kh_ || cga_tile_m_ % rows ||
                cga_tile_m_ / rows != qh_ / heads || limit < resident_units_ || limit > initial_wave_limit_)
                invalid("invalid native THD initial-wave geometry");
            unit_rows_          = rows;
            unit_heads_         = heads;
            initial_wave_limit_ = limit;
        }
    }

    py::object
    bind(const py::handle &pack,
         const std::vector<int64_t> &indices,
         int64_t workspace,
         py::object stream,
         py::object scale,
         int64_t gate_index) const {
        if (bi_om_offset_ >= 0)
            invalid("a plan with a merged-O scratch binds through execute (its slot locks are reset there)");
        auto bound = bind_launch(pack, indices, workspace, std::move(stream), std::move(scale), gate_index);
        if (bound.sibling) invalid("this launch runs the plan's unsplit sibling, which binds through execute");
        return bound.frame;
    }

    py::tuple
    bind_quantized(const py::handle &pack,
                   const std::vector<int64_t> &indices,
                   int64_t workspace,
                   py::object stream) const {
        if (!quantized_) invalid("bind_quantized requires a per-tensor FP8 plan");
        auto bound = bind_launch(pack, indices, workspace, std::move(stream), py::none(), -1);
        return py::make_tuple(bound.frame, bound.identity, bound.amax);
    }

    BoundLaunch
    bind_launch(const py::handle &pack,
                const std::vector<int64_t> &indices,
                int64_t workspace,
                py::object stream,
                py::object scale,
                int64_t gate_index) const {
        const size_t base_roles = mx_scales_ ? NumRoles : (quantized_ ? PerTensorNumRoles : HalfNumRoles);
        if (indices.size() != base_roles + (has_origins_ ? 5 : 0))
            invalid("native THD binding has the wrong number of role indices");
        const auto facts = read_native_operand_views(pack, indices);
        // The epilogue gate is outside the role pack: its own index (-1 = none), validated both ways like every other
        // compile-time presence contract (a gate on an ungated plan, no gate on a gated one).
        NativeOperandView gate;
        if (gate_index >= 0) gate = read_native_operand_views(pack, {gate_index})[0];
        if (has_gate_ && !gate.filled)
            invalid("gate is required by this compiled specialization (constructed with sample_gate)");
        if (!has_gate_ && gate.filled) invalid("this specialization was compiled without an epilogue gate");
        BoundLaunch bound;
        bound.frame = bind_facts(
            facts, has_gate_ ? &gate : nullptr, workspace, std::move(stream), std::move(scale), &bound.sibling);
        if (bound.sibling) return bound;
        if (quantized_) bind_quantized_scalars(facts, bound, workspace);
        if (has_lse_ && lse_padded_) bound.padded_lse = facts[LSE].pointer;
        return bound;
    }

    py::object
    bind_facts(const std::vector<NativeOperandView> &facts,
               const NativeOperandView *gate,
               int64_t workspace,
               py::object stream,
               py::object scale,
               bool *sibling) const {
        std::array<Geometry, 4> geometry;
        for (size_t i = Q; i <= O; ++i) {
            const auto &f = required(facts, i);
            // NVFP4 K/V: an FP4 container's observed geometry is already in bytes; bind its bytes.
            const bool fp4_bytes = kv_pack_ == 2 && (i == K || i == V) && f.dtype.code == kDLFloat4_e2m1fn &&
                                   f.dtype.bits == 4 && f.dtype.lanes == 2;
            if (!fp4_bytes && !dtype_is(f, dtype_code_[i], dtype_bits_[i]))
                invalid(std::string(names[i]) + ": runtime buffer dtype does not match its declaration");
            on_device(f, names[i]);
            if (f.pointer % 16 != 0)
                invalid(std::string(names[i]) +
                        ": runtime buffer base address must be 16-byte aligned (TMA global-address rule)");
        }
        const auto &q_lens  = required(facts, QLens);
        const auto &kv_lens = required(facts, KVLens);
        const int64_t b     = numel(q_lens) - ((lens_form_ & 1) ? 1 : 0);
        if (fixed_batch_ && b != b_)
            invalid("this artifact requires exactly " + std::to_string(b_) + " sequences; got " + std::to_string(b));
        if (b <= 0 || b > b_)
            invalid("seq_q_lens describes " + std::to_string(b) + " sequences; this plan is prepared for 1.." +
                    std::to_string(b_));
        if (has_lse_ && lse_padded_ && b != b_)
            invalid("a per-batch padded Stats buffer is declared for " + std::to_string(b_) + " sequences; running " +
                    std::to_string(b) + " is not supported");
        const int64_t nk = add(b, (lens_form_ & 2) ? 1 : 0);
        if (numel(kv_lens) != nk)
            invalid("seq_kv_lens must describe the same " + std::to_string(b) + " sequences as seq_q_lens");
        for (size_t i = Q; i <= O; ++i) {
            if (!paged_ || i == Q || i == O) geometry[i] = resolve(facts[i], i, b);
        }
        Geometry gate_geometry{0, 0, 0, 0};
        if (has_gate_) {
            // G is bound exactly like Q / O: Q's dtype, this plan's device, a 16-byte-aligned base (the gate tile is a
            // TMA load), the declared (token, head, elem) strides in the packed (T, H, D) or the graph's (B, H, S, D)
            // form.
            if (!dtype_is(*gate, gate_code_, 16))
                invalid("gate: runtime buffer dtype does not match its declaration (the gate is Q's dtype)");
            on_device(*gate, "gate");
            if (gate->pointer % 16 != 0)
                invalid("gate: runtime buffer base address must be 16-byte aligned (TMA global-address rule)");
            gate_geometry = resolve_declared(*gate, "gate", gate_decl_, 16, b);
        }
        check_lens(q_lens, "q_lens", add(b, (lens_form_ & 1) ? 1 : 0));
        check_lens(kv_lens, "kv_lens", nk);

        py::object origin_ptrs = py::none();
        if (has_origins_) {
            py::list pointers;
            const size_t base_roles = mx_scales_ ? NumRoles : (quantized_ ? PerTensorNumRoles : HalfNumRoles);
            for (size_t i = 0; i < 5; ++i) {
                const auto &offset = facts[base_roles + i];
                if (!origin_bits_[i]) {
                    if (offset.filled) invalid("unexpected THD physical-offset operand");
                    pointers.append(py::none());
                    continue;
                }
                if (!offset.filled) invalid("THD physical-offset operand is required");
                on_device(offset, "THD physical offsets");
                if (!dtype_is(offset, kDLInt, origin_bits_[i]) || !contiguous(offset) || numel(offset) != b + 1 ||
                    (span(offset) >= 0 && span(offset) < b + 1) || !offset.pointer ||
                    offset.pointer % (origin_bits_[i] / 8))
                    invalid("THD physical offsets require contiguous declared-width B+1 storage");
                pointers.append(py::int_(offset.pointer));
            }
            origin_ptrs = py::tuple(pointers);
        }

        const auto &lse         = facts[LSE];
        int64_t lse_capacity    = -1;
        int64_t lse_head_stride = lse_head_stride_;
        if (has_lse_) {
            if (!lse.filled) invalid("lse_tensor is required by this compiled specialization");
            on_device(lse, "lse_tensor");
            if (!dtype_is(lse, kDLFloat, 32)) invalid("lse_tensor must be float32");
            if (lse.pointer % 4 != 0) invalid("lse_tensor must be 4-byte aligned");
            lse_head_stride = check_stats_layout(lse);
            if (lse_padded_) {
                if (numel(lse) != lse_elements_)
                    invalid("padded lse_tensor must have B*H_q*S_q_max = " + std::to_string(lse_elements_) +
                            " elements");
                if (span(lse) >= 0 && span(lse) < lse_span_)
                    invalid("padded lse_tensor observed storage must cover the declared strides");
                if (lse_elements_ && !lse.pointer) invalid("padded lse_tensor requires a non-null address");
                add(lse.pointer, multiply(lse_span_, 4));
            } else if (lse_head_major_ && lse_head_stride) {
                if (span(lse) >= 0 && span(lse) < multiply(qh_, lse_head_stride))
                    invalid("head-major lse_tensor observed storage must hold H_q*head_stride elements");
                if (span(lse) < 0 && numel(lse) < multiply(qh_, lse_head_stride))
                    invalid("head-major lse_tensor must hold H_q*head_stride elements");
            } else {
                if (span(lse) < 0)
                    invalid("lse_tensor: a ragged Stats operand needs a sized buffer, not a bare address");
                lse_capacity = span(lse) / qh_;
            }
        } else if (lse.filled) {
            invalid("this specialization was compiled without a Stats output; construct the API without sample_lse");
        }
        const std::array<std::tuple<Role, bool, const char *>, 2> score_roles{
            std::tuple<Role, bool, const char *>{ScoreMax, has_score_max_, "score_max"},
            std::tuple<Role, bool, const char *>{ScoreSumExp, has_score_sum_exp_, "score_sum_exp"}};
        for (const auto &[role, present, label] : score_roles) {
            const auto &score = facts[role];
            if (!present) {
                if (score.filled)
                    invalid(std::string("this specialization was compiled without ") + label +
                            "; construct the API without it");
                continue;
            }
            if (!score.filled) invalid(std::string(label) + " is required by this compiled specialization");
            on_device(score, label);
            if (!dtype_is(score, kDLFloat, 32)) invalid(std::string(label) + " must be float32");
            if (score.pointer % 4 != 0) invalid(std::string(label) + " must be 4-byte aligned");
            bool same = score.shape.size() == lse.shape.size();
            for (size_t i = 0; same && i < score.shape.size(); ++i)
                same = score.shape[i] == lse.shape[i] && (score.shape[i] == 1 || stride(score, i) == stride(lse, i));
            if (!same) invalid(std::string(label) + " must have the same shape and strides as the Stats operand");
            if (span(score) >= 0 ? (span(lse) >= 0 && span(score) < span(lse)) : (!lse_head_major_ && !lse_padded_))
                invalid(std::string(label) + " observed storage must cover the Stats operand's");
        }
        int64_t tq = std::min(capacity(facts[Q], geometry[Q], "q"), capacity(facts[O], geometry[O], "o"));
        if (total_q_ >= 0) tq = std::min(tq, total_q_);
        if (lse_capacity >= 0) tq = std::min(tq, lse_capacity);
        // Spare backing storage does not enlarge the declared live-Q bound.
        // Fewer than two partials of a fixed row budget: the unsplit sibling serves the launch.
        if (splits_ > 1 && split_rows_ && !unsplit_sibling_.is_none() && split_rows_ / std::max<int64_t>(tq, 1) < 2) {
            *sibling = true;
            return py::none();
        }
        if (splits_ > 1) tq = std::min(tq, split_rows_ ? split_rows_ : split_capacity_);
        // Head padding occupies storage, not logical tokens. Keep the full
        // observed-span check above and check logical rows against bounded Q.
        // Live rows are at most b * S_q (seq_len_q <= S_q), so a single-request
        // (1, H_q, S_q, 1) view below the packed-Q capacity still covers them (#1482).
        const int64_t live_q = live_sq_max_ > 0 ? std::min(tq, multiply(b, live_sq_max_)) : tq;
        if (has_lse_ && !lse_padded_ && lse_head_major_ && lse_head_stride &&
            numel(lse) < multiply(qh_, std::min(live_q, lse_head_stride)))
            invalid("head-major lse_tensor logical shape must cover bounded packed Q");
        // The gate must cover every packed Q token the launch addresses: a shorter gate buffer is a caller error, never
        // a silently shortened launch (Q / O / Stats bound tq above; the gate is an INPUT the kernel reads for each of
        // them).
        if (has_gate_ && capacity(*gate, gate_geometry, "gate") < tq)
            invalid("gate must cover the packed Q tokens: its buffer holds fewer rows than the bound Q / O");
        // Empty Q still initializes padded Stats or quantized Amax/scalars.
        // Finish binding validation before authorizing those writes.
        if (tq == 0 && !(has_lse_ && lse_padded_) && !quantized_) return py::none();
        int64_t tkv = 0;
        if (!paged_) {
            tkv = std::min(capacity(facts[K], geometry[K], "k"), capacity(facts[V], geometry[V], "v"));
            if (total_kv_ >= 0) tkv = std::min(tkv, total_kv_);
        }
        if (has_sink_) {
            const auto &sink = required(facts, Sinks);
            on_device(sink, "sinks");
            if (!dtype_is(sink, kDLFloat, 32) || numel(sink) != qh_ || !contiguous(sink))
                invalid("sinks must be contiguous float32 with exactly H_q elements");
            if (sink.pointer % 4) invalid("sinks must be 4-byte aligned");
            if (span(sink) >= 0 && span(sink) < qh_) invalid("sinks observed storage is too small");
        } else if (facts[Sinks].filled) {
            invalid("this specialization was compiled without a sink; construct the API with has_sink");
        }
        py::object origin_caps = py::none();
        if (has_origin_caps_) {
            const int64_t stats_tokens =
                !has_lse_
                    ? 0
                    : (lse_capacity >= 0 ? lse_capacity : (lse_head_major_ && lse_head_stride ? lse_head_stride : tq));
            // Paged K/V carry no origin (their pages are bound through the block table).
            origin_caps = py::make_tuple(capacity(facts[Q], geometry[Q], "q"),
                                         paged_ ? 0 : capacity(facts[K], geometry[K], "k"),
                                         paged_ ? 0 : capacity(facts[V], geometry[V], "v"),
                                         capacity(facts[O], geometry[O], "o"),
                                         stats_tokens);
        }
        if (!workspace) invalid("prepared THD requires a non-null workspace");
        if (workspace % workspace_alignment_ != 0)
            invalid("the workspace must be " + std::to_string(workspace_alignment_) + "-byte aligned");

        // Copy references to immutable constants, then replace invocation-local
        // slots. No frame or runtime pointer is ever written into the plan.
        py::list frame(template_);
        if (has_origins_) put(frame, OriginPtrs, std::move(origin_ptrs));
        if (has_origin_caps_) put(frame, OriginCaps, std::move(origin_caps));
        for (size_t i = Q; i <= O; ++i) {
            put(frame, pointer_slots[i], py::int_(facts[i].pointer));
            if (!paged_ || i == Q || i == O)
                put(frame, stride_slots[i], py::make_tuple(geometry[i].token, geometry[i].token, geometry[i].head));
        }
        put(frame, QLensPtr, py::int_(q_lens.pointer));
        put(frame, KVLensPtr, py::int_(kv_lens.pointer));
        if (has_lse_) put(frame, LSEPtr, py::int_(lse.pointer));
        if (has_score_max_) put(frame, ScoreMaxPtr, py::int_(facts[ScoreMax].pointer));
        if (has_score_sum_exp_) put(frame, ScoreSumExpPtr, py::int_(facts[ScoreSumExp].pointer));
        if (has_gate_) {
            put(frame, GatePtr, py::int_(gate->pointer));
            put(frame, GateStrides, py::make_tuple(gate_geometry.token, gate_geometry.token, gate_geometry.head));
        }
        if (paged_) tkv = bind_paged(frame, facts, b);
        if (tq == 0) return py::none();
        if (!paged_ && tkv == 0) {
            // Descriptor-only K/V dummy rows alias Q/O. Zero device KV lengths
            // make setup/kernel skip all reads, exactly as in the existing ABI.
            tkv = 1;
            put(frame, KPtr, py::int_(facts[Q].pointer));
            put(frame, VPtr, py::int_(facts[O].pointer));
            const int64_t dk = declarations_[K][1] / kv_pack_, dv = declarations_[V][1] / kv_pack_;
            put(frame, KStrides, py::make_tuple(multiply(kh_, dk), multiply(kh_, dk), dk));
            put(frame, VStrides, py::make_tuple(multiply(kh_, dv), multiply(kh_, dv), dv));
        }
        if (has_lse_ && !lse_padded_ && lse_head_major_)
            put(frame, LSEExtent, py::int_(lse_head_stride ? lse_head_stride : tq));
        put(frame, ProblemSize, py::make_tuple(b, qh_, kh_, tq, tkv, 0));
        // Sum of per-sequence ceil divisions <= ceil(total capacity / tile) + B - 1.
        // Rebind a safe grid without reading device lengths or mutating the plan.
        const int64_t units  = multiply(multiply(add((tq - 1) / unit_rows_, b), unit_heads_), splits_);
        int64_t launch_units = std::min(units_, units);
        if (initial_wave_limit_) {
            const int64_t bound = std::min(wave_envelope_, units);
            launch_units        = bound <= initial_wave_limit_ ? bound : resident_units_;
        }
        put(frame, ThdUnits, py::int_(launch_units));
        put(frame, SinksPtr, py::int_(has_sink_ ? facts[Sinks].pointer : 0));
        put(frame, MetaPtr, py::int_(workspace));
        put(frame, ODescPtr, py::int_(add(workspace, off_o_desc_)));
        if (bi_om_offset_ >= 0) put(frame, OPartialPtr, py::int_(add(workspace, bi_om_offset_)));
        if (splits_ > 1) {
            put(frame, OPartialPtr, py::int_(add(workspace, off_partial_o_)));
            put(frame, LSEPartialPtr, py::int_(add(workspace, off_partial_lse_)));
            const int64_t dv  = declarations_[V][1];
            const int64_t row = multiply(qh_, dv);
            put(frame, PartialOStrides, py::make_tuple(multiply(tq, row), row, dv));
        }
        put(frame, Stream, std::move(stream));
        if (!scale.is_none()) put(frame, ScaleSoftmaxLog2, std::move(scale));
        return py::tuple(frame);
    }

    bool
    execute(const py::handle &pack,
            const std::vector<int64_t> &indices,
            int64_t workspace,
            py::object stream,
            py::object scale,
            int64_t gate_index,
            py::object o_scale         = py::none(),
            py::object kv_block_scales = py::none(),
            py::object key_mask        = py::none(),
            py::object attn_scale      = py::none()) const {
        if (o_scale.is_none() != (o_scale_index_ == SIZE_MAX))
            invalid(o_scale.is_none() ? "this plan needs its o_scale (descale_v) per call"
                                      : "this plan takes no o_scale");
        if (kv_block_scales.is_none() == side_scales_)
            invalid(kv_block_scales.is_none() ? "this K/V plan needs its side scales per call"
                                              : "this plan takes no K/V side scales");
        if (key_mask.is_none() == key_mask_)
            invalid(key_mask.is_none() ? "this plan needs its key_mask per call" : "this plan takes no key_mask");
        if (attn_scale.is_none() == device_scale_)
            invalid(attn_scale.is_none() ? "this plan needs its device attn_scale per call"
                                         : "this plan takes no device attn_scale");
        auto bound = bind_launch(pack, indices, workspace, stream, scale, gate_index);
        if (bound.sibling)
            return py::cast<const SdpaThdBinder &>(unsplit_sibling_)
                .execute(pack,
                         indices,
                         workspace,
                         stream,
                         scale,
                         gate_index,
                         o_scale,
                         kv_block_scales,
                         key_mask,
                         attn_scale);
        if ((!o_scale.is_none() || !kv_block_scales.is_none() || !key_mask.is_none() || !attn_scale.is_none()) &&
            !bound.frame.is_none()) {
            py::list args(bound.frame);
            if (!attn_scale.is_none()) args[attn_scale_index_] = attn_scale;
            if (!o_scale.is_none()) args[o_scale_index_] = o_scale;
            if (!kv_block_scales.is_none()) {
                // (sf_k_ptr, sf_k_strides, sf_v_ptr, sf_v_strides), validated against the graph's declaration in
                // Python.
                auto sf = py::cast<py::tuple>(kv_block_scales);
                if (sf.size() != 4) invalid("K/V side scales are (k_ptr, k_strides, v_ptr, v_strides)");
                args[sf_index_[0]] = sf[0];
                args[sf_index_[2]] = sf[1];
                args[sf_index_[1]] = sf[2];
                args[sf_index_[3]] = sf[3];
            }
            if (!key_mask.is_none()) {
                // (key_mask_ptr, (batch, row) element strides), validated against the graph's declaration in Python.
                auto km = py::cast<py::tuple>(key_mask);
                if (km.size() != 2) invalid("a key_mask is (ptr, (batch, row) strides)");
                args[key_mask_index_[0]] = km[0];
                args[key_mask_index_[1]] = km[1];
            }
            bound.frame = py::tuple(args);
        }
        // Binding (including all quantized scalars) finishes before any write.
        // The seed is an existing declared operation, including empty Q.
        if (bound.padded_lse)
            seed_stats_(bound.padded_lse, lse_fill_plan_, neg_inf_, stream.is_none() ? py::int_(0) : py::int_(stream));
        if (bound.identity) fill_word_(bound.identity, 1, 0x3f800000, py::int_(stream));
        py::object &frame = bound.frame;
        if (frame.is_none()) {
            // Preserve the existing quantized empty-Q contract: there is no
            // attention host to reset Amax_O, so clear its current output word.
            if (quantized_) zero_word_(bound.amax, 4, py::int_(stream));
            return false;
        }
        if (bi_om_offset_ >= 0) reset_bi_om_locks(add(workspace, bi_om_offset_), stream);
        // Retain the official Python tvm-ffi entry: it owns error conversion and
        // the stable tuple/stream ABI. No private TVM object layouts or new build
        // dependency. Observation and validation stay entirely native above.
        py::object result = py::steal<py::object>(PyObject_CallObject(fn_.ptr(), frame.ptr()));
        if (!result) throw py::python_error();
        return true;
    }

    int64_t
    ordered_workspace_bytes() const {
        return scratch_bytes_;
    }

    void
    set_unsplit_sibling(py::object sibling) {
        if (!split_rows_ || !py::isinstance<SdpaThdBinder>(sibling) ||
            py::cast<const SdpaThdBinder &>(sibling).splits_ != 1 ||
            py::cast<const SdpaThdBinder &>(sibling).scratch_bytes_ > scratch_bytes_)
            invalid("an unsplit sibling serves a device-chosen split within its workspace");
        unsplit_sibling_ = std::move(sibling);
    }

    void
    reset_bi_om_locks(int64_t locks, const py::object &stream) const {
        // Every slot starts free for this launch, on its stream. Never left to the kernel: the caller's workspace is
        // uninitialized at first use and other plans write it between launches.
        const auto fn = memset_d32_async();
        if (!fn)
            invalid("resetting the merged-O scratch's slot locks needs the CUDA driver entry point cuMemsetD32Async");
        const int64_t handle = stream.is_none() ? 0 : py::cast<int64_t>(py::int_(stream));
        const auto status    = fn(static_cast<CUdeviceptr>(locks),
                               0u,
                               static_cast<size_t>(bi_om_lock_words_),
                               reinterpret_cast<CUstream>(static_cast<intptr_t>(handle)));
        if (status != CUDA_SUCCESS)
            invalid("cuMemsetD32Async failed resetting the merged-O scratch's slot locks (CUresult " +
                    std::to_string(static_cast<int>(status)) + ")");
    }

    py::object
    execute_ordered(py::handle schema,
                    py::handle buffers,
                    py::handle tensor_uids,
                    const py::dict &auto_bindings,
                    py::handle workspace,
                    py::handle override_uids,
                    py::handle override_shapes,
                    py::handle override_strides,
                    const std::vector<int64_t> &indices,
                    py::object stream) const {
        DLDevice workspace_device{};
        auto read = read_ordered_binding(schema,
                                         buffers,
                                         tensor_uids,
                                         auto_bindings,
                                         workspace,
                                         override_uids,
                                         override_shapes,
                                         override_strides,
                                         &workspace_device);
        // Complete unsupported producer protocols in the existing shared Python
        // normalizer. Never re-read supported operands or discard observations.
        if (scratch_bytes_ < 0 || o_scale_index_ != SIZE_MAX || side_scales_ || key_mask_ || device_scale_ ||
            !py::cast<py::list>(read[1]).empty() || read[2].is_none())
            return read;
        const auto extent = py::cast<py::tuple>(read[2]);
        const int64_t ptr = py::cast<int64_t>(extent[0]);
        if (scratch_bytes_) {
            if (!ptr)
                invalid("requires a " + std::to_string(scratch_bytes_) +
                        "-byte workspace but execute() received none; allocate graph.get_workspace_size() bytes");
            const int64_t bytes = py::cast<int64_t>(extent[1]);
            if (bytes < scratch_bytes_)
                invalid("needs a " + std::to_string(scratch_bytes_) + "-byte workspace, got " + std::to_string(bytes) +
                        " bytes (size it with graph.get_workspace_size())");
            // The shared reader observed this call's device with its extent.
            // Reuse that fact, not a cached placement or a second Python query.
            if (workspace_device.device_type != kDLCUDA || workspace_device.device_id != device_)
                invalid("workspace must be on CUDA device " + std::to_string(device_));
        }
        execute(read[0], indices, ptr, std::move(stream), py::none(), -1);
        return py::none();
    }

   private:
    // Per-tensor FP8 also binds Scale_S / Descale_S (the kernels scale O by their product).
    size_t
    last_scalar_role() const {
        return mx_scales_ ? AmaxO : ScaleS;
    }
    void
    bind_quantized_scalars(const std::vector<NativeOperandView> &facts, BoundLaunch &bound, int64_t workspace) const {
        if (!workspace || workspace % 16) invalid("prepared FP8 requires an aligned caller workspace");
        const auto scratch = add(workspace, quant_offset_), identity = add(scratch, 4), end = add(identity, 4);
        std::array<int64_t, 7> pointers{};
        for (size_t role = mx_scales_ ? AmaxO : DescaleQ; role <= last_scalar_role(); ++role) {
            const auto &f = facts[role];
            int64_t ptr;
            if (!f.filled) {
                ptr = role == AmaxO ? scratch : identity;
                if (role != AmaxO) bound.identity = identity;
            } else {
                on_device(f, names[role]);
                if (!dtype_is(f, kDLFloat, 32) || numel(f) != 1 || !contiguous(f) || !f.pointer || f.pointer % 4 ||
                    (span(f) >= 0 && span(f) < 1))
                    invalid(std::string(names[role]) +
                            " must be one aligned float32 device element with sufficient storage when observed");
                if (role == AmaxO && !has_amax_) invalid("this specialization does not produce amax_o");
                ptr = f.pointer;
            }
            pointers[role - DescaleQ] = ptr;
        }
        bound.amax          = pointers[AmaxO - DescaleQ];
        const auto amax_end = add(bound.amax, 4);
        if (facts[AmaxO].filled && workspace < amax_end && bound.amax < end)
            invalid("prepared FP8 workspace overlaps amax_o");
        for (size_t role = Q; role < facts.size(); ++role) {
            const auto &f = facts[role];
            if (!f.filled || role == AmaxO) continue;
            int64_t bytes = f.observed_bytes;
            if (bytes < 0) {
                int64_t extent = 1;
                bool empty     = false;
                for (size_t dim = 0; dim < f.shape.size(); ++dim) {
                    if (f.shape[dim] < 0 || stride(f, dim) < 0) invalid("operand geometry must be nonnegative");
                    empty |= f.shape[dim] == 0;
                    if (f.shape[dim]) extent = add(extent, multiply(f.shape[dim] - 1, stride(f, dim)));
                }
                bytes = empty ? 0 : multiply(extent, (f.dtype.bits + 7) / 8);
            }
            if (!bytes) continue;
            const auto operand_end = add(f.pointer, bytes);
            const auto base_roles  = mx_scales_ ? NumRoles : PerTensorNumRoles;
            const auto name        = has_origins_ && role >= base_roles ? "THD physical offsets" : names[role];
            if (workspace < operand_end && f.pointer < end)
                invalid("prepared FP8 workspace overlaps " + std::string(name));
            if (bound.amax < operand_end && f.pointer < amax_end) invalid("amax_o overlaps " + std::string(name));
        }
        if (mx_scales_) {
            for (size_t role = DescaleQ; role <= ScaleO; ++role)
                if (facts[role].filled) invalid("MXFP8 scalar-output plans do not consume per-tensor scales");
            if (bound.frame.is_none()) {
                mx_scales_->bind(facts, SfQ, nullptr, true, false, b_, 0, 0, 0);
            }
        }
        if (!bound.frame.is_none()) {
            py::list frame(bound.frame);
            if (mx_scales_) mx_scales_->bind(facts, SfQ, &frame, true, false, b_, 0, 0, 0);
            for (size_t role = mx_scales_ ? AmaxO : DescaleQ; role <= last_scalar_role(); ++role)
                frame[quant_indices_[role - DescaleQ]] = py::int_(pointers[role - DescaleQ]);
            bound.frame = py::tuple(frame);
        }
    }

    static int64_t
    integer(const py::object &spec, const char *name) {
        return py::cast<int64_t>(spec.attr(name));
    }
    static int64_t
    optional_integer(const py::object &spec, const char *name) {
        auto value = spec.attr(name);
        if (value.is_none()) return -1;
        const int64_t result = py::cast<int64_t>(value);
        if (result < 0) invalid(std::string(name) + " must be nonnegative or None");
        return result;
    }
    static const NativeOperandView &
    required(const std::vector<NativeOperandView> &facts, size_t role) {
        if (!facts[role].filled) invalid(std::string(names[role]) + " is required");
        return facts[role];
    }
    void
    on_device(const NativeOperandView &f, const char *name) const {
        if (f.device_type != -1 && (f.device_type != kDLCUDA || f.device_id != device_)) {
            invalid(std::string(name) + " must be on CUDA device " + std::to_string(device_) + " (this plan's)");
        }
    }
    void
    check_lens(const NativeOperandView &f, const char *name, int64_t n) const {
        on_device(f, name);
        if (!dtype_is(f, kDLInt, 32)) invalid(std::string(name) + " must be int32");
        if (numel(f) != n) invalid(std::string(name) + " must have " + std::to_string(n) + " elements");
        if (!contiguous(f) || f.observed_contiguous == 0)
            invalid(std::string(name) + " must be contiguous (read as a flat operand)");
        if (f.pointer % 4 != 0) invalid(std::string(name) + " must be 4-byte aligned");
        if ((span(f) >= 0 && span(f) < n) || (f.observed_numel >= 0 && f.observed_numel < n))
            invalid(std::string(name) + " observed storage is too small for its effective length");
    }
    Geometry
    resolve(const NativeOperandView &f, size_t role, int64_t b) const {
        if (kv_pack_ == 2 && (role == K || role == V)) {
            // NVFP4: the declaration counts values; the packed buffer, its strides and the kernel's TMA count bytes.
            auto decl = declarations_[role];
            for (size_t axis : {1, 2, 3}) decl[axis] /= kv_pack_;
            return resolve_declared(f, names[role], decl, dtype_bits_[role], b);
        }
        return resolve_declared(f, names[role], declarations_[role], dtype_bits_[role], b);
    }
    Geometry
    resolve_declared(const NativeOperandView &f,
                     const char *name,
                     const std::array<int64_t, 6> &decl,
                     int bits,
                     int64_t b) const {
        const int64_t h = decl[0], d = decl[1];
        int64_t ts, hs, es;
        if (numel(f) == 0) {
            ts = decl[2];
            hs = decl[3];
            es = decl[4];
        } else if (f.shape.size() == 4) {
            // (1, H, T, D) is the one-batch view of the packed buffer; ragged offsets and observed storage bound the
            // tokens.
            if ((f.shape[0] != b && f.shape[0] != 1) || f.shape[1] != h || f.shape[3] != d)
                invalid(std::string(name) + ": effective shape must be (B, H, S, D) or (1, H, T, D) for this plan");
            ts = stride(f, 2);
            hs = stride(f, 1);
            es = stride(f, 3);
        } else if (f.shape.size() == 3) {
            if (f.shape[1] != h || f.shape[2] != d)
                invalid(std::string(name) + ": a packed THD buffer is (T, H, D) for this plan");
            ts = stride(f, 0);
            hs = stride(f, 1);
            es = stride(f, 2);
        } else {
            invalid(std::string(name) + ": a THD operand is (T, H, D) or the graph's (B, H, S, D)");
        }
        if (es != 1) invalid(std::string(name) + ": the head dim must be contiguous (elem stride 1)");
        if (hs < d || hs % (128 / bits) != 0)
            invalid(std::string(name) + ": head stride must cover the head dim and be a 16-byte multiple");
        const int64_t row = add(multiply(h - 1, hs), d);
        if (ts < row || ts % (128 / bits) != 0)
            invalid(std::string(name) + ": token stride must cover the heads and be a 16-byte multiple");
        return {ts, hs, es, row};
    }
    static int64_t
    capacity(const NativeOperandView &f, const Geometry &g, const char *name) {
        const int64_t n = span(f);
        if (n < 0) invalid(std::string(name) + " was passed as a bare address; a ragged operand needs a sized buffer");
        return n < g.row ? 0 : (n - g.row) / g.token + 1;
    }
    int64_t
    check_stats_layout(const NativeOperandView &f) const {
        if (lse_padded_) {
            if ((f.shape.size() == 3 || f.shape.size() == 4) && stride(f, 0) == lse_strides_[0] &&
                stride(f, 1) == lse_strides_[1] && stride(f, 2) == lse_strides_[2])
                return lse_head_stride_;
            if (!contiguous(f)) invalid("padded lse_tensor strides must be the declared strides or contiguous storage");
            return lse_head_stride_;
        }
        if (numel(f) == 0 || (f.shape.size() <= 2 && contiguous(f))) return lse_head_stride_;
        int64_t hs, ts;
        if (f.shape.size() == 4 || (f.shape.size() == 3 && lse_head_major_)) {
            hs = stride(f, 1);
            ts = stride(f, 2);
        } else if (f.shape.size() == 3) {
            hs = stride(f, 1);
            ts = stride(f, 0);
        } else if (f.shape.size() == 2) {
            hs = stride(f, lse_head_major_ ? 0 : 1);
            ts = stride(f, lse_head_major_ ? 1 : 0);
        } else {
            invalid("lse_tensor: unsupported Stats geometry");
        }
        if (lse_head_major_) {
            if (ts != 1) invalid("head-major lse_tensor must have the token axis contiguous");
            if (hs <= 0) invalid("head-major lse_tensor head stride must be positive");
            if (lse_stride_override_) return hs;
            if (lse_head_stride_ && hs != lse_head_stride_)
                invalid("head-major lse_tensor head stride must be the declared head stride");
        } else if (hs != 1 || ts != qh_) {
            invalid("token-major lse_tensor must be packed (T, H): head stride 1, token stride H_q");
        }
        return lse_head_stride_;
    }
    struct TableGeometry {
        int64_t batch, pages, batch_stride, page_stride;
    };

    TableGeometry
    table_geometry(const NativeOperandView &f, size_t role, int64_t b) const {
        const auto name = names[role];
        on_device(f, name);
        if (!dtype_is(f, kDLInt, 32)) invalid(std::string(name) + " must be int32");
        if (!f.pointer || f.pointer % 4) invalid(std::string(name) + " must have a non-null, 4-byte-aligned address");
        const bool rank4 = f.shape.size() == 4;
        if ((!rank4 && f.shape.size() != 2) || (rank4 && (f.shape[1] != 1 || f.shape[3] != 1)))
            invalid(std::string(name) + " must be (B, max_pages) or (B, 1, max_pages, 1)");
        TableGeometry g{f.shape[0], f.shape[rank4 ? 2 : 1], stride(f, 0), stride(f, rank4 ? 2 : 1)};
        if (g.batch < b || g.pages <= 0 || g.batch_stride < 0 || g.page_stride < 0)
            invalid(std::string(name) + " needs covering dimensions and nonnegative strides");
        const auto need = add(add(multiply(b - 1, g.batch_stride), multiply(g.pages - 1, g.page_stride)), 1);
        if (span(f) >= 0 && span(f) < need) invalid(std::string(name) + " observed storage is too small");
        return g;
    }

    std::array<int64_t, 3>
    pool_geometry(const NativeOperandView &f, size_t role) const {
        const auto name = std::string(names[role]);
        const auto d    = declarations_[role][1] / kv_pack_;  // NVFP4: the pool's bytes per key and head
        const bool hnd  = role == V ? paged_v_hnd_ : paged_hnd_;
        if (f.shape.size() != 4 || f.shape[0] <= 0 || f.shape[1] != kh_ || f.shape[2] != page_size_ || f.shape[3] != d)
            invalid(name + ": a page pool must be (n_pages, H_kv, page_size, D)");
        if (stride(f, 3) != 1) invalid(name + ": the page pool's head dim must be contiguous");
        if ((stride(f, 1) > stride(f, 2)) != hnd)
            invalid(name + ": page pool layout differs from the compiled HND/NHD specialization");
        // Same storage-order canonicalization as dense_bind_strides: unused
        // singleton strides are not observable. Every stepped axis is covering
        // and TMA-aligned; observed storage remains a separate per-call bound.
        const int64_t h = hnd ? page_size_ : kh_, seq = hnd ? kh_ : page_size_;
        int64_t bs = stride(f, 0), hs = stride(f, hnd ? 2 : 1), ss = stride(f, hnd ? 1 : 2);
        if (h == 1) hs = d;
        if (seq == 1) ss = multiply(h, hs);
        if (f.shape[0] == 1) bs = multiply(seq, ss);
        const int64_t align_elements = 128 / dtype_bits_[role];
        if (hs < d || ss < multiply(h, hs) || bs < multiply(seq, ss) || hs % align_elements || ss % align_elements ||
            (f.shape[0] > 1 && bs % align_elements))
            invalid(name + ": page-pool strides must be covering and 16-byte aligned");
        const int64_t token = hnd ? hs : ss, head = hnd ? ss : hs;
        const auto need =
            add(add(add(multiply(f.shape[0] - 1, bs), multiply(page_size_ - 1, token)), multiply(kh_ - 1, head)), d);
        if (span(f) >= 0 && span(f) < need) invalid(name + ": page pool observed storage is too small");
        return {bs, token, head};
    }

    int64_t
    bind_paged(py::list &frame, const std::vector<NativeOperandView> &facts, int64_t b) const {
        const auto &kt = required(facts, KTable), &vt = required(facts, VTable);
        const auto kg = table_geometry(kt, KTable, b), vg = table_geometry(vt, VTable, b);
        if (kg.pages != vg.pages) invalid("paged K/V tables must share max_pages");
        if (!has_v_table_strides_ && (kg.batch_stride != vg.batch_stride || kg.page_stride != vg.page_stride))
            invalid("paged K/V tables must share strides on this host");
        if (has_v_table_strides_) frame[table_v_strides_index_] = py::make_tuple(vg.batch_stride, vg.page_stride);
        const auto ks = pool_geometry(facts[K], K), vs = pool_geometry(facts[V], V);
        if (facts[K].shape[0] != facts[V].shape[0]) invalid("K and V pools must hold the same number of pages");
        put(frame, KStrides, py::make_tuple(ks[0], ks[1], ks[2]));
        put(frame, VStrides, py::make_tuple(vs[0], vs[1], vs[2]));
        put(frame, KTablePtr, py::int_(kt.pointer));
        put(frame, VTablePtr, py::int_(vt.pointer));
        put(frame, TableStrides, py::make_tuple(kg.batch_stride, kg.page_stride));
        put(frame, NumPages, py::int_(facts[K].shape[0]));
        return multiply(kg.pages, page_size_);
    }

    void
    put(py::list &frame, HostSlot slot, py::object value) const {
        frame[index_[slot]] = std::move(value);
    }

    py::object fn_, owner_, fill_word_, zero_word_;
    py::object lse_fill_plan_, seed_stats_, neg_inf_;
    py::tuple template_;
    size_t o_scale_index_ = SIZE_MAX;
    int64_t kv_pack_      = 1;
    bool side_scales_     = false;
    std::array<size_t, 4> sf_index_{SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
    bool key_mask_ = false;
    std::array<size_t, 2> key_mask_index_{SIZE_MAX, SIZE_MAX};
    bool device_scale_       = false;
    size_t attn_scale_index_ = SIZE_MAX;
    std::array<size_t, NumHostSlots> index_;
    std::array<std::array<int64_t, 6>, 4> declarations_;
    std::array<int, 4> dtype_code_, dtype_bits_;
    bool has_origins_     = false;
    bool has_origin_caps_ = false;
    std::array<int64_t, 5> origin_bits_{};
    bool has_gate_ = false;
    int gate_code_ = kDLBfloat;
    std::array<int64_t, 6> gate_decl_{};
    std::array<size_t, 7> quant_indices_;
    bool has_v_table_strides_     = false;
    size_t table_v_strides_index_ = 0;
    std::unique_ptr<SdpaMxScaleBinding> mx_scales_;
    int64_t scratch_bytes_ = 0;
    int64_t quant_offset_  = 0;
    bool quantized_ = false, has_amax_ = false;
    int64_t b_, qh_, kh_, device_, lens_form_, off_o_desc_, total_q_, total_kv_, lse_head_stride_;
    int64_t bi_om_offset_     = -1;
    int64_t bi_om_lock_words_ = 0;
    int64_t cga_tile_m_, units_, page_size_, workspace_alignment_;
    int64_t wave_envelope_ = 0, resident_units_ = 0, initial_wave_limit_ = 0;
    int64_t unit_rows_, unit_heads_;
    int64_t splits_ = 1, split_capacity_ = 0, off_partial_o_ = 0, off_partial_lse_ = 0, split_rows_ = 0;
    py::object unsplit_sibling_ = py::none();
    bool pointer_split_         = false;  // the spec's pointer_split: partials of a pointer host without tensor maps
    int64_t sq_max_ = 0, lse_elements_ = 0, lse_span_ = 0, live_sq_max_ = -1;
    std::array<int64_t, 3> lse_strides_{};
    bool lse_padded_    = false;
    bool has_score_max_ = false, has_score_sum_exp_ = false;
    bool has_lse_, has_sink_, lse_head_major_, lse_stride_override_, paged_, paged_hnd_, paged_v_hnd_, fixed_batch_;
};

}  // namespace

void
init_sdpa_thd_binding(py::module_ &m) {
    py::class_<SdpaThdBinder>(m, "_SdpaThdBinder")
        .def(py::init<const py::object &>(), py::arg("spec"))
        .def_prop_ro("ordered_workspace_bytes", &SdpaThdBinder::ordered_workspace_bytes)
        .def("execute_ordered",
             &SdpaThdBinder::execute_ordered,
             py::arg("schema"),
             py::arg("buffers"),
             py::arg("tensor_uids"),
             py::arg("auto_bindings"),
             py::arg("workspace").none(),
             py::arg("override_uids").none(),
             py::arg("override_shapes").none(),
             py::arg("override_strides").none(),
             py::arg("indices"),
             py::arg("stream").none())
        .def_prop_ro_static("supports_physical_origins", [](py::object) { return true; })
        // A device-chosen split whose bound Q tokens leave fewer than two partials runs set_unsplit_sibling's plan.
        .def_prop_ro_static("supports_unsplit_sibling", [](py::object) { return true; })
        .def("set_unsplit_sibling", &SdpaThdBinder::set_unsplit_sibling, py::arg("sibling"))
        // The batch-invariant D256 prefill's merged-O scratch (bi_om_offset spec attribute) in o_partial_ptr.
        .def_prop_ro_static("supports_bi_om_scratch", [](py::object) { return true; })
        // ... and the reset of its leading slot locks (bi_om_lock_words) before every launch.
        .def_prop_ro_static("supports_bi_om_locks", [](py::object) { return true; })
        .def_prop_ro_static("supports_physical_origin_caps", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_fp8_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_fp8_origin_maps", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_mxfp8_origin_maps", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_mxfp8_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_native_d576", [](py::object) { return true; })
        .def_prop_ro_static("supports_mixed_fp8_kv", [](py::object) { return true; })
        .def_prop_ro_static("supports_o_scale", [](py::object) { return true; })
        .def_prop_ro_static("supports_kv_side_scales", [](py::object) { return true; })
        // Per-(token, KV head) scales over ragged (nonpaged THD) FP8 K / V.
        .def_prop_ro_static("supports_ragged_kv_scale_th", [](py::object) { return true; })
        // NVFP4 K / V (packed bytes with E4M3 block scales) over ragged (nonpaged THD) K / V.
        .def_prop_ro_static("supports_ragged_nvfp4_kv", [](py::object) { return true; })
        // The batch-invariant class's per-row key mask over THD queries, bound per call (``key_mask`` of execute).
        .def_prop_ro_static("supports_key_mask_thd", [](py::object) { return true; })
        // A device-resident FP32 attn_scale, bound per call (``attn_scale`` of execute) into attn_scale_ptr.
        .def_prop_ro_static("supports_device_attn_scale", [](py::object) { return true; })
        .def_prop_ro_static("supports_native_d576_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_thd_score_outputs", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_fp8_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_fp8_s_scales", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_split_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_d128_split_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_d192_split_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_initial_waves", [](py::object) { return true; })
        .def_prop_ro_static("supports_initial_wave_geometry", [](py::object) { return true; })
        .def_prop_ro_static("supports_thd_unit_geometry", [](py::object) { return true; })
        .def_prop_ro_static("supports_stats_stride_override", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_sm90_paged_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_pointer_paged_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_split_sink", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_d64_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_d64_split_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_d64_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_d256_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_paged_d256_split_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_d256_split_physical_origins", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_d256_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_packed_split", [](py::object) { return true; })
        .def_prop_ro_static("supports_nonpaged_d128_packed_split", [](py::object) { return true; })
        // The epilogue gate as a per-call THD slot (the f16/bf16 d256 THD prefill): a Python side that needs it reads
        // this property and declines typed on an older extension instead of launching a gated kernel with a null gate
        // pointer.
        .def_prop_ro_static("supports_epilogue_gate", [](py::object) { return true; })
        // The gate over PAGED pools (the shared SM100 d256 body compiled for cc 10.7, the serving EXTEND form): the
        // adapter's paged x gate admission reads this property and declines typed on an older extension, whose
        // constructor above refused a gated paged plan.
        .def_prop_ro_static("supports_paged_epilogue_gate", [](py::object) { return true; })
        .def("bind",
             &SdpaThdBinder::bind,
             py::arg("pack"),
             py::arg("indices"),
             py::arg("workspace"),
             py::arg("stream"),
             py::arg("scale") = py::none(),
             py::arg("gate")  = -1)
        .def("bind_quantized",
             &SdpaThdBinder::bind_quantized,
             py::arg("pack"),
             py::arg("indices"),
             py::arg("workspace"),
             py::arg("stream"))
        .def("execute",
             &SdpaThdBinder::execute,
             py::arg("pack"),
             py::arg("indices"),
             py::arg("workspace"),
             py::arg("stream"),
             py::arg("scale")           = py::none(),
             py::arg("gate")            = -1,
             py::arg("o_scale")         = py::none(),
             py::arg("kv_block_scales") = py::none(),
             py::arg("key_mask")        = py::none(),
             py::arg("attn_scale")      = py::none());
}

}  // namespace python_bindings
}  // namespace cudnn_frontend
