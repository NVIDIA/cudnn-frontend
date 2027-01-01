// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// The variant pack, held as DLTensors rather than python objects.
//
// `__dlpack_c_exchange_api__` is a vtable on the buffer's TYPE whose
// dltensor_from_py_object_no_sync fills a caller-provided DLTensor in place --
// no capsule, no allocation. This file consumes it to read the caller's
// operands and implements it so the operands it hands a kernel are read the same
// way, which is why nothing is given up by refusing to pass the caller's
// object through.
//
// A producer without the vtable is not an error: read_operand returns false and
// python fills that operand from its own reader, so a mixed pack costs the sum of
// its parts.
#include "variant_pack.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include "dlpack/dlpack.h"

namespace py = nanobind;

namespace cudnn_frontend {
namespace python_bindings {

namespace {

// The vtable is a property of the type, and the DLPack docs tell consumers to
// cache it per type. A handful of buffer types occur in one process.
constexpr int kTypeCacheSlots = 8;

struct TypeCache {
    py::ft_mutex mutex;
    PyTypeObject *types[kTypeCacheSlots]     = {};
    DLPackExchangeAPI *apis[kTypeCacheSlots] = {};
    // The type's is_neg / is_conj methods (torch's lazy sign and conjugate bits, which DLPack cannot carry), or null.
    PyObject *is_neg[kTypeCacheSlots]  = {};
    PyObject *is_conj[kTypeCacheSlots] = {};
    // Entries are append-only and never modified or reclaimed after publication.
    // A release store publishes both arrays; readers acquire the prefix length
    // once and never inspect slots beyond that immutable prefix.
    std::atomic<int> count{0};
};

TypeCache &
type_cache() {
    static TypeCache cache;
    return cache;
}

// The newest table in the producer's chain whose layout matches the one this
// was compiled against, or null.
//
// The protocol requires this walk: a table is only safe to call when its major
// version is ours, and a producer that has moved on keeps older tables reachable
// through prev_api for exactly this reason. Skipping the check would mean
// calling function pointers at offsets that a future major version is free to
// move -- a crash years later, in code that had been correct all along.
DLPackExchangeAPI *
compatible_api(DLPackExchangeAPI *api) {
    for (int hops = 0; api != nullptr && hops < 8; hops++) {
        if (api->header.version.major == DLPACK_MAJOR_VERSION) return api;
        api = reinterpret_cast<DLPackExchangeAPI *>(api->header.prev_api);
    }
    return nullptr;
}

// The producer's exchange vtable, or null when its type does not implement the
// protocol at a version we speak. A missing attribute is the common case for
// older frameworks, not an error, so the python exception it raises is
// swallowed and the caller falls back to reading the buffer from python.
// The probes are borrowed from the cache, which never evicts, or owned by the entry for a type the full cache
// could not take.
struct ExchangeEntry {
    DLPackExchangeAPI *api = nullptr;
    PyObject *is_neg       = nullptr;
    PyObject *is_conj      = nullptr;
    bool owned             = false;

    ExchangeEntry() = default;
    ExchangeEntry(DLPackExchangeAPI *a, PyObject *neg, PyObject *conj, bool own = false)
        : api(a), is_neg(neg), is_conj(conj), owned(own) {}
    ExchangeEntry(const ExchangeEntry &) = delete;
    ExchangeEntry &
    operator=(const ExchangeEntry &) = delete;
    ExchangeEntry(ExchangeEntry &&other) noexcept
        : api(other.api), is_neg(other.is_neg), is_conj(other.is_conj), owned(other.owned) {
        other.owned = false;
    }
    ExchangeEntry &
    operator=(ExchangeEntry &&) = delete;
    ~ExchangeEntry() {
        if (owned) {
            Py_XDECREF(is_neg);
            Py_XDECREF(is_conj);
        }
    }
};

// A callable attribute of the type, as a new reference, or null.
PyObject *
type_method(PyTypeObject *type, const char *name) {
    PyObject *method = PyObject_GetAttrString(reinterpret_cast<PyObject *>(type), name);
    if (method == nullptr) {
        PyErr_Clear();
        return nullptr;
    }
    if (!PyCallable_Check(method)) {
        Py_DECREF(method);
        return nullptr;
    }
    return method;
}

ExchangeEntry
exchange_entry_for(PyObject *obj) {
    PyTypeObject *type  = Py_TYPE(obj);
    TypeCache &cache    = type_cache();
    const int published = cache.count.load(std::memory_order_acquire);
    for (int i = 0; i < published; i++) {
        if (cache.types[i] == type) return ExchangeEntry(cache.apis[i], cache.is_neg[i], cache.is_conj[i]);
    }
    // Attribute lookup and capsule destruction can run Python and re-enter
    // this function. Never hold the cache mutex across either operation.
    PyObject *capsule      = PyObject_GetAttrString(reinterpret_cast<PyObject *>(type), "__dlpack_c_exchange_api__");
    DLPackExchangeAPI *api = nullptr;
    if (capsule == nullptr) {
        PyErr_Clear();
    } else {
        api = compatible_api(static_cast<DLPackExchangeAPI *>(PyCapsule_GetPointer(capsule, "dlpack_exchange_api")));
        Py_DECREF(capsule);
        if (api == nullptr) PyErr_Clear();
    }
    // Only a hit is cached. A type can acquire the vtable AFTER we first look:
    // on torch builds without it natively, tvm-ffi installs one when it is
    // imported, and a graph normalized before that import would otherwise be
    // pinned to the python fallback for the life of the process.
    //
    // Keyed on the type's ADDRESS, so the entry must own a reference: a heap
    // type that got collected could be replaced by a different type allocated
    // at the same address, and this would hand out its vtable. The cache never
    // evicts, so this pins at most kTypeCacheSlots types.
    if (api == nullptr) return ExchangeEntry{};
    // Looked up outside the mutex (attribute lookup can run Python); the cache takes ownership when it publishes.
    PyObject *is_neg  = type_method(type, "is_neg");
    PyObject *is_conj = type_method(type, "is_conj");
    {
        py::ft_lock_guard lock(cache.mutex);
        const int count = cache.count.load(std::memory_order_relaxed);
        // Another thread (or a reentrant lookup) may have published it first.
        for (int i = 0; i < count; i++) {
            if (cache.types[i] == type) {
                Py_XDECREF(is_neg);
                Py_XDECREF(is_conj);
                return ExchangeEntry(cache.apis[i], cache.is_neg[i], cache.is_conj[i]);
            }
        }
        if (count < kTypeCacheSlots) {
            Py_INCREF(reinterpret_cast<PyObject *>(type));
            cache.types[count]   = type;
            cache.apis[count]    = api;
            cache.is_neg[count]  = is_neg;
            cache.is_conj[count] = is_conj;
            cache.count.store(count + 1, std::memory_order_release);
            return ExchangeEntry(api, is_neg, is_conj);
        }
    }
    // The cache is full: this read owns the probes.
    return ExchangeEntry{api, is_neg, is_conj, true};
}

DLPackExchangeAPI *
exchange_api_for(PyObject *obj) {
    return exchange_entry_for(obj).api;
}

// True when ``method(buffer)`` returns True.
bool
lazy_bit_set(PyObject *method, PyObject *buffer) {
    if (method == nullptr) return false;
    PyObject *result = PyObject_CallOneArg(method, buffer);
    if (result == nullptr) throw py::python_error();
    const bool set = result == Py_True;
    Py_DECREF(result);
    return set;
}

// A torch view with the lazy negative or conjugate bit exports its storage, which holds the un-negated /
// un-conjugated values: refuse it rather than read the opposite sign.
void
refuse_lazy_bits(const ExchangeEntry &entry, PyObject *buffer, DLDataType dtype, int64_t uid, size_t index) {
    const char *bit = nullptr;
    if (lazy_bit_set(entry.is_neg, buffer)) {
        bit = "negative bit set (resolve it with .resolve_neg())";
    } else if (dtype.code == kDLComplex && lazy_bit_set(entry.is_conj, buffer)) {
        bit = "conjugate bit set (resolve it with .resolve_conj())";
    }
    if (bit == nullptr) return;
    const std::string what =
        uid >= 0 ? "the buffer for tensor uid " + std::to_string(uid) : "buffer " + std::to_string(index);
    throw py::value_error((what + " is a lazy view whose memory holds the opposite values: it has the " + bit).c_str());
}

// The name each DLPack (code, bits) travels under in the kernels' vocabulary,
// which is torch's spelling minus the "torch." prefix.
std::string
dtype_name(DLDataType dtype) {
    const int code = dtype.code;
    const int bits = dtype.bits;
    if (code == kDLFloat) {
        if (bits == 16) return "float16";
        if (bits == 32) return "float32";
        if (bits == 64) return "float64";
    } else if (code == kDLBfloat && bits == 16) {
        return "bfloat16";
    } else if (code == kDLInt) {
        if (bits == 8) return "int8";
        if (bits == 32) return "int32";
        if (bits == 64) return "int64";
    } else if (code == kDLUInt && bits == 8) {
        return "uint8";
    } else if (code == kDLBool) {
        return "bool";
    } else if (code == kDLFloat8_e4m3fn) {
        return "float8_e4m3fn";
    } else if (code == kDLFloat8_e5m2) {
        return "float8_e5m2";
    } else if (code == kDLFloat8_e8m0fnu) {
        return "float8_e8m0fnu";
    } else if (code == kDLFloat4_e2m1fn && bits == 4 && dtype.lanes == 2) {
        return "float4_e2m1fn_x2";  // two elements per slot, as torch spells the storage dtype
    }
    std::string name = "code" + std::to_string(code) + "_" + std::to_string(bits);
    if (dtype.lanes != 1) {
        name += "_x" + std::to_string(dtype.lanes);
    }
    return name;
}

bool
is_dense(const DLTensor &t) {
    if (t.strides == nullptr) return true;  // compact by definition
    int64_t expect = 1;
    for (int d = t.ndim - 1; d >= 0; d--) {
        if (t.shape[d] != 1 && t.strides[d] != expect) return false;
        expect *= t.shape[d];
    }
    return true;
}

// One operand. The shape and stride live here rather than behind the DLTensor's
// pointers so a operand stays valid once the producer's own DLTensor is gone.
struct Operand {
    void *data       = nullptr;
    int32_t ndim     = 0;
    DLDataType dtype = {0, 0, 1};
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;  // empty means compact row-major
    bool filled = false;
    // What the PRODUCER said about its buffer, kept apart from the effective (graph-described /
    // overridden) geometry above: the element span it guarantees addressable (-1: unknown, a bare
    // address) and its DLPack device (-1: unknown). An engine deriving a capacity reads these.
    int64_t observed_bytes       = -1;  // producer's guaranteed span, in BYTES (its own element width)
    int32_t observed_device_type = -1;
    int32_t observed_device_id   = -1;
    int64_t observed_numel       = -1;  // producer's logical element count (-1: unknown)
    int8_t observed_contiguous   = -1;  // -1: unknown, 0: non-contiguous, 1: row-major contiguous
};

// Emit effective strides into either a native vector or a Python list.
// Empty producer strides mean compact.
template <typename Store>
void
write_effective_strides(const Operand &operand, Store &&store) {
    if (!operand.stride.empty()) {
        for (size_t d = 0; d < operand.stride.size(); ++d) store(d, operand.stride[d]);
        return;
    }
    int64_t running = 1;
    for (int d = operand.ndim - 1; d >= 0; --d) {
        store(d, running);
        if (d > 0) running *= operand.shape[d];
    }
}

// Slots from the base to one past the last addressed slot.
int64_t
span_of(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride) {
    int64_t span = 1;
    for (size_t d = 0; d < shape.size(); d++) span += (shape[d] - 1) * stride[d];
    return span;
}

// Slots from the base to one past the highest addressed slot (a zero or negative stride adds none; empty strides are
// compact); false when an extent is negative or the count does not fit in int64.
bool
forward_span_of(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride, int64_t &span) {
    const int64_t limit = std::numeric_limits<int64_t>::max();
    for (int64_t extent : shape)
        if (extent < 0) return false;
    for (int64_t extent : shape)
        if (extent == 0) return span = 0, true;
    span = 1;
    for (size_t d = 0; d < shape.size(); d++) {
        const int64_t steps = shape[d] - 1;
        if (stride.empty()) {
            if (span > limit / shape[d]) return false;
            span *= shape[d];
        } else if (stride[d] > 0 && steps > 0) {
            if (steps > (limit - span) / stride[d]) return false;
            span += steps * stride[d];
        }
    }
    return true;
}

// Element count; false when an extent is negative or the count does not fit in int64.
bool
checked_numel_of(const std::vector<int64_t> &shape, int64_t &count) {
    count = 1;
    for (int64_t extent : shape) {
        if (extent < 0) return false;
        if (extent == 0) return count = 0, true;
        if (count > std::numeric_limits<int64_t>::max() / extent) return false;
        count *= extent;
    }
    return true;
}

// Row-major contiguity matching PyTorch is_contiguous() (empty strides mean compact;
// any zero extent is contiguous; singleton axes are ignored; overflow-safe).
bool
is_row_major_contiguous(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride) {
    if (stride.empty()) return true;
    if (stride.size() != shape.size()) return false;
    for (int64_t extent : shape) {
        if (extent < 0) return false;
    }
    for (int64_t extent : shape) {
        if (extent == 0) return true;
    }
    const int64_t limit = std::numeric_limits<int64_t>::max();
    int64_t running     = 1;
    for (size_t d = shape.size(); d-- > 0;) {
        if (shape[d] == 1) continue;
        if (stride[d] != running || shape[d] > limit / running) return false;
        running *= shape[d];
    }
    return true;
}

void
record_observed_layout(Operand &operand) {
    int64_t count = 0;
    if (checked_numel_of(operand.shape, count)) {
        operand.observed_numel      = count;
        operand.observed_contiguous = is_row_major_contiguous(operand.shape, operand.stride) ? 1 : 0;
    } else {
        operand.observed_numel      = -1;
        operand.observed_contiguous = 0;
    }
}

// Bytes of a storage slot whose dtype fills whole bytes (fp4 x 2 lanes is one), else 0: never re-described.
int64_t
whole_slot_bytes(DLDataType dtype) {
    const int64_t bits = static_cast<int64_t>(dtype.bits) * dtype.lanes;
    return bits % 8 == 0 ? bits / 8 : 0;
}

// Whole bytes that `slots` packed slots of the dtype fill; false with no stated width or a count past int64.
bool
packed_bytes_of(int64_t slots, DLDataType dtype, int64_t &bytes) {
    const int64_t bits = static_cast<int64_t>(dtype.bits) * dtype.lanes;
    if (bits <= 0 || slots < 0 || slots > std::numeric_limits<int64_t>::max() / bits) return false;
    bytes = slots * bits / 8;
    return true;
}

// Whether two layouts address the same elements in another axis order: equal (extent, stride) pairs over the
// non-singleton axes, as multisets.
bool
same_axes_permuted(const std::vector<int64_t> &shape,
                   const std::vector<int64_t> &stride,
                   const std::vector<int64_t> &want_shape,
                   const std::vector<int64_t> &want_stride) {
    auto axes = [](const std::vector<int64_t> &n, const std::vector<int64_t> &st) {
        std::vector<std::pair<int64_t, int64_t>> out;
        for (size_t d = 0; d < n.size() && d < st.size(); d++)
            if (n[d] != 1) out.emplace_back(n[d], st[d]);
        std::sort(out.begin(), out.end());
        return out;
    };
    if (stride.size() != shape.size() || want_stride.size() != want_shape.size()) return false;
    return axes(shape, stride) == axes(want_shape, want_stride);
}

std::vector<int64_t>
dense_stride_of(const std::vector<int64_t> &shape) {
    std::vector<int64_t> dense(shape.size(), 1);
    for (int d = static_cast<int>(shape.size()) - 2; d >= 0; d--) dense[d] = dense[d + 1] * shape[d + 1];
    return dense;
}

// Row-major dense on its non-singleton axes (a singleton's stride is free).
bool
dense_on_extents(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride) {
    if (stride.size() != shape.size()) return false;
    int64_t dense = 1;
    for (size_t d = shape.size(); d-- > 0;) {
        if (shape[d] != 1 && stride[d] != dense) return false;
        dense *= shape[d];
    }
    return true;
}

bool
dense_on_any_axis_order(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride) {
    if (!stride.empty() && stride.size() != shape.size()) return false;
    int64_t count = 0;
    if (!checked_numel_of(shape, count)) return false;
    if (count == 0) return true;
    if (stride.empty()) return true;

    std::vector<std::pair<int64_t, int64_t>> axes;
    for (size_t d = 0; d < shape.size(); d++) {
        if (shape[d] <= 1) continue;
        if (stride[d] <= 0) return false;
        axes.emplace_back(stride[d], shape[d]);
    }
    std::sort(axes.begin(), axes.end());
    int64_t expected_stride = 1;
    for (const auto &[actual_stride, extent] : axes) {
        if (actual_stride != expected_stride || expected_stride > std::numeric_limits<int64_t>::max() / extent)
            return false;
        expected_stride *= extent;
    }
    return expected_stride == count;
}

// A cuDNN (element) geometry as the STORAGE-slot geometry a buffer reports
// (graph_types.storage_geometry): fp4 packs two elements per slot along the
// unit-stride axis, so that extent halves and every other stride halves with it.
// False when the packed extent is odd (no slot geometry spells it).
bool
storage_geometry_of(std::vector<int64_t> &shape, std::vector<int64_t> &stride, bool fp4) {
    if (stride.empty()) stride = dense_stride_of(shape);
    if (!fp4) return true;
    for (size_t c = 0; c < shape.size(); c++) {
        if (stride[c] != 1 || shape[c] <= 1 || shape[c] % 2) continue;
        bool ok = true;
        for (size_t j = 0; j < stride.size(); j++)
            if (j != c && stride[j] != 1 && stride[j] % 2) ok = false;
        if (!ok) continue;
        shape[c] /= 2;
        for (size_t j = 0; j < stride.size(); j++)
            if (j != c && stride[j] != 1) stride[j] /= 2;
        return true;
    }
    return false;
}

// (shape, stride) re-expressed in the axis order `reference` uses (_pygraph._in_axis_order_of):
// both orders rank their axes the same way by stride, which gives the permutation.
void
in_axis_order_of(std::vector<int64_t> &shape, std::vector<int64_t> &stride, const std::vector<int64_t> &reference) {
    const size_t n = shape.size();
    if (n != stride.size() || n != reference.size()) return;
    // Stable descending sorts preserve index order at ties. If every pair has
    // the same inversion in both stride vectors, the permutation is identity.
    // Bound the quadratic check; larger ranks keep the original sorting path.
    if (n <= 8) {
        bool identity = true;
        for (size_t i = 0; identity && i < n; ++i)
            for (size_t j = i + 1; j < n; ++j)
                if ((stride[i] < stride[j]) != (reference[i] < reference[j])) {
                    identity = false;
                    break;
                }
        if (identity) return;
    }
    std::vector<size_t> by_stride(n), ref(n);
    for (size_t i = 0; i < n; i++) by_stride[i] = ref[i] = i;
    std::stable_sort(by_stride.begin(), by_stride.end(), [&](size_t a, size_t b) { return stride[a] > stride[b]; });
    std::stable_sort(ref.begin(), ref.end(), [&](size_t a, size_t b) { return reference[a] > reference[b]; });
    std::vector<size_t> perm(n);
    for (size_t rank = 0; rank < n; rank++) perm[ref[rank]] = by_stride[rank];
    std::vector<int64_t> s2(n), t2(n);
    for (size_t i = 0; i < n; i++) {
        s2[i] = shape[perm[i]];
        t2[i] = stride[perm[i]];
    }
    shape  = std::move(s2);
    stride = std::move(t2);
}

}  // namespace

// The STORAGE-slot geometry every variant-pack slot was declared with. A
// declaration does not change between executes, so python builds this once per
// graph and the pack compares a caller's buffer against it in one crossing
// (VariantPackNative::describe_from) rather than two per operand per call.
class DeclaredLayout {
   public:
    struct Slot {
        std::vector<int64_t> shape;
        std::vector<int64_t> stride;
        int64_t slot_bytes   = 0;  // 0: width unknown, never re-described from
        int64_t span         = 0;
        DLDataType dtype     = {0, 0, 1};  // bits == 0: no DLPack spelling, the buffer's own dtype stands
        bool present         = false;
        bool preserve_extent = false;
    };

    explicit DeclaredLayout(size_t n) : slots_(n) {}

    void
    set(size_t index,
        std::vector<int64_t> shape,
        std::vector<int64_t> stride,
        int64_t slot_bytes,
        int dtype_code       = 0,
        int dtype_bits       = 0,
        int dtype_lanes      = 1,
        bool preserve_extent = false) {
        if (shape.size() != stride.size()) {
            throw py::value_error(("declared shape and stride must have the same rank; got " +
                                   std::to_string(shape.size()) + " and " + std::to_string(stride.size()) +
                                   " for slot " + std::to_string(index))
                                      .c_str());
        }
        Slot &slot      = slots_.at(index);
        slot.span       = span_of(shape, stride);
        slot.shape      = std::move(shape);
        slot.stride     = std::move(stride);
        slot.slot_bytes = slot_bytes;
        slot.dtype      = DLDataType{
            static_cast<uint8_t>(dtype_code), static_cast<uint8_t>(dtype_bits), static_cast<uint16_t>(dtype_lanes)};
        slot.present         = true;
        slot.preserve_extent = preserve_extent;
    }

    // A slot whose declaration has a dtype but no storage geometry (no dims, or an
    // fp4 extent no slot geometry spells): overrides still speak its dtype.
    void
    set_dtype(size_t index, int dtype_code, int dtype_bits, int dtype_lanes) {
        Slot &slot = slots_.at(index);
        slot.dtype = DLDataType{
            static_cast<uint8_t>(dtype_code), static_cast<uint8_t>(dtype_bits), static_cast<uint16_t>(dtype_lanes)};
    }

    const std::vector<Slot> &
    slots() const {
        return slots_;
    }

    size_t
    size() const {
        return slots_.size();
    }

   private:
    std::vector<Slot> slots_;
};

// A pack's operand, exposed to a kernel. It implements the same exchange protocol
// it was read through, so a consumer that has the fast path for a torch tensor
// has it for this too.
class OperandBuffer {
   public:
    OperandBuffer(Operand operand, int32_t device_id) : operand_(std::move(operand)) {
        tensor_.data        = operand_.data;
        tensor_.device      = DLDevice{kDLCUDA, device_id};
        tensor_.ndim        = operand_.ndim;
        tensor_.dtype       = operand_.dtype;
        tensor_.shape       = operand_.shape.empty() ? nullptr : operand_.shape.data();
        tensor_.strides     = operand_.stride.empty() ? nullptr : operand_.stride.data();
        tensor_.byte_offset = 0;
    }

    // tensor_ points into operand_'s vectors, so a copy would leave the new
    // object's DLTensor describing the old one's storage. Operands are always
    // heap-allocated and handed out by pointer, so nothing needs to copy one.
    OperandBuffer(const OperandBuffer &) = delete;
    OperandBuffer &
    operator=(const OperandBuffer &) = delete;
    OperandBuffer(OperandBuffer &&)  = delete;
    OperandBuffer &
    operator=(OperandBuffer &&) = delete;

    const DLTensor &
    tensor() const {
        return tensor_;
    }

    // What the producer behind this view held (-1: unknown), whatever the view was described as since.
    int64_t
    producer_bytes() const {
        return operand_.observed_bytes;
    }

    int64_t
    producer_numel() const {
        return operand_.observed_numel;
    }

    int8_t
    producer_contiguous() const {
        return operand_.observed_contiguous;
    }

    int64_t
    data_ptr() const {
        return reinterpret_cast<int64_t>(tensor_.data);
    }

    std::vector<int64_t>
    shape() const {
        return operand_.shape;
    }

    std::vector<int64_t>
    stride() const {
        if (!operand_.stride.empty()) return operand_.stride;
        std::vector<int64_t> dense(operand_.ndim, 1);
        for (int d = operand_.ndim - 2; d >= 0; d--) dense[d] = dense[d + 1] * operand_.shape[d + 1];
        return dense;
    }

    // One axis of it, the way a framework tensor is asked (stride(-1)).
    int64_t
    stride_at(int64_t dim) const {
        int64_t axis = dim < 0 ? dim + operand_.ndim : dim;
        if (axis < 0 || axis >= operand_.ndim)
            throw py::index_error(("stride(): dimension " + std::to_string(dim) + " is out of range for a " +
                                   std::to_string(operand_.ndim) + "-D operand")
                                      .c_str());
        return stride()[axis];
    }

    // The bare dtype NAME, which is what a kernel means when it asks a buffer
    // for its dtype: they all reach it through str(x.dtype).split(".")[-1], so
    // a torch tensor's "torch.bfloat16" and this "bfloat16" answer the same.
    std::string
    dtype() const {
        return dtype_name(operand_.dtype);
    }

    // Bytes per storage slot: an fp4 slot is 4 bits x 2 lanes = one byte.
    int64_t
    element_size() const {
        return (static_cast<int64_t>(operand_.dtype.bits) * operand_.dtype.lanes + 7) / 8;
    }

    int64_t
    numel() const {
        int64_t n = 1;
        for (int64_t extent : operand_.shape) n *= extent;
        return n;
    }

    int64_t
    nbytes() const {
        return numel() * element_size();
    }

    int64_t
    length() const {
        return operand_.shape.empty() ? 0 : operand_.shape[0];
    }

    py::tuple
    dlpack_device() const {
        return py::make_tuple(static_cast<int>(kDLCUDA), tensor_.device.device_id);
    }

    // A differently shaped view of the same memory, with one -1 wildcard. Only
    // meaningful for a dense operand, which is why a strided one is refused rather
    // than silently reinterpreted.
    OperandBuffer *
    reshape(std::vector<int64_t> shape) const {
        if (!operand_.stride.empty() && !is_dense(tensor_))
            throw py::value_error("cannot reshape a non-contiguous variant-pack operand");
        int64_t numel = 1;
        for (int64_t extent : operand_.shape) numel *= extent;
        int64_t fixed = 1;
        int wildcard  = -1;
        for (size_t d = 0; d < shape.size(); d++) {
            if (shape[d] == -1) {
                if (wildcard >= 0) throw py::value_error("reshape accepts at most one -1");
                wildcard = static_cast<int>(d);
            } else {
                fixed *= shape[d];
            }
        }
        if (wildcard >= 0) {
            if (fixed == 0 || numel % fixed != 0)
                throw py::value_error(
                    ("cannot reshape " + std::to_string(numel) + " elements to the requested shape").c_str());
            shape[wildcard] = numel / fixed;
        } else if (fixed != numel) {
            throw py::value_error(
                ("cannot reshape " + std::to_string(numel) + " elements to " + std::to_string(fixed)).c_str());
        }
        Operand out = operand_;
        out.shape   = std::move(shape);
        out.ndim    = static_cast<int32_t>(out.shape.size());
        out.stride.clear();  // dense by construction, as the reshape required
        return new OperandBuffer(out, tensor_.device.device_id);
    }

    // A checked metadata-only view; logical index mapping is proved by the caller.
    OperandBuffer *
    metadata_view(const std::vector<int64_t> &shape, const std::vector<int64_t> &strides) const {
        return make_metadata_view(shape, strides, source_geometry());
    }

    // The same slots read as another type of the same width: an fp4 output is written through an int8 carrier.
    OperandBuffer *
    storage_view(int dtype_code, int dtype_bits) const {
        if (dtype_bits != 8 * element_size()) throw py::value_error("storage view must keep the slot width");
        Operand out = operand_;
        out.dtype   = DLDataType{static_cast<uint8_t>(dtype_code), static_cast<uint8_t>(dtype_bits), 1};
        return new OperandBuffer(std::move(out), tensor_.device.device_id);
    }

    // Fold only affine leading batch axes. Unlike reshape, this preserves the
    // matrix strides and gaps between matrices; it never copies or owns storage.
    OperandBuffer *
    flatten_batch() const {
        const auto &shape = operand_.shape;
        if (shape.size() < 2) throw py::value_error("matrix batch view requires rank >= 2");
        const auto strides = view_strides();
        const auto source  = checked_geometry(shape, strides);
        const size_t row = shape.size() - 2, column = shape.size() - 1;
        int64_t pitch = 0;
        bool active   = false;
        for (size_t i = 0; i < row; ++i)
            if (shape[i] != 1) {
                pitch  = strides[i];
                active = true;
            }
        if (!active)
            pitch = row > 0 ? strides[row - 1]
                            : std::max(checked_multiply(shape[row], strides[row]),
                                       checked_multiply(shape[column], strides[column]));
        int64_t batch = 1;
        for (size_t i = row; i-- > 0;) {
            if (shape[i] != 1 && (pitch == 0 || strides[i] != checked_multiply(pitch, batch)))
                throw py::value_error("matrix batch axes are not affine and cannot be folded without copying");
            batch = checked_multiply(batch, shape[i]);
        }
        return make_metadata_view({batch, shape[row], shape[column]}, {pitch, strides[row], strides[column]}, source);
    }

    // The same memory with its axes relabelled; exact for a strided operand too.
    OperandBuffer *
    permute(const std::vector<int64_t> &axes) const {
        if (axes.size() != static_cast<size_t>(operand_.ndim))
            throw py::value_error(
                ("permute needs one axis per dimension: this operand is " + std::to_string(operand_.ndim) + "-D")
                    .c_str());
        std::vector<bool> seen(axes.size(), false);
        Operand out = operand_;
        out.stride.assign(operand_.ndim, 1);
        if (operand_.stride.empty()) {
            for (int d = operand_.ndim - 2; d >= 0; d--) out.stride[d] = out.stride[d + 1] * operand_.shape[d + 1];
        } else {
            out.stride = operand_.stride;
        }
        const std::vector<int64_t> from_stride = out.stride;
        for (size_t d = 0; d < axes.size(); d++) {
            int64_t axis = axes[d] < 0 ? axes[d] + operand_.ndim : axes[d];
            if (axis < 0 || axis >= operand_.ndim || seen[axis])
                throw py::value_error("permute axes must be a permutation of the operand's dimensions");
            seen[axis]    = true;
            out.shape[d]  = operand_.shape[axis];
            out.stride[d] = from_stride[axis];
        }
        return new OperandBuffer(std::move(out), tensor_.device.device_id);
    }

    // Row-major contiguous by construction, so this is the identity a caller
    // written against a framework tensor expects to be able to call.
    py::object
    contiguous(py::object self) const {
        return self;
    }

    // The capsule form of the same tensor, for a consumer that does not read
    // the exchange vtable -- cute's from_dlpack at compile time is the one that
    // matters here. It costs an allocation where the vtable costs none, which
    // is why it is not what the per-launch path uses.
    //
    // Ownership transfers with the capsule, per DLPack: the struct carries its
    // own copy of the shape and stride and a deleter that frees them, so it
    // outlives this operand rather than aliasing storage the operand owns.
    //
    // Unversioned only: max_version is ignored and the capsule is always
    // "dltensor". The consumer this exists for is cute's compile-time
    // from_dlpack; tvm-ffi reads a operand through the exchange vtable and never
    // gets here.
    py::capsule
    dlpack(py::object /*stream*/, py::object /*max_version*/) const {
        struct Owned {
            DLManagedTensor managed;
            std::vector<int64_t> shape;
            std::vector<int64_t> stride;
        };
        auto *owned                      = new Owned{{}, operand_.shape, operand_.stride};
        owned->managed.dl_tensor         = tensor_;
        owned->managed.dl_tensor.shape   = owned->shape.empty() ? nullptr : owned->shape.data();
        owned->managed.dl_tensor.strides = owned->stride.empty() ? nullptr : owned->stride.data();
        owned->managed.manager_ctx       = owned;
        owned->managed.deleter = [](DLManagedTensor *self) { delete static_cast<Owned *>(self->manager_ctx); };
        PyObject *capsule      = PyCapsule_New(&owned->managed, "dltensor", [](PyObject *capsule) {
            // only reached when nobody consumed it: a consumer renames the
            // capsule to "used_dltensor" and takes the deleter over
            if (PyCapsule_IsValid(capsule, "dltensor")) {
                auto *managed = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(capsule, "dltensor"));
                if (managed != nullptr && managed->deleter != nullptr) managed->deleter(managed);
            }
        });
        if (capsule == nullptr) {
            delete owned;
            throw py::python_error();
        }
        return py::steal<py::capsule>(capsule);
    }

   private:
    struct ViewGeometry {
        int64_t volume;
        int64_t storage_span;
    };

    static int64_t
    checked_multiply(int64_t a, int64_t b) {
        if (a < 0 || b < 0 || (b != 0 && a > std::numeric_limits<int64_t>::max() / b))
            throw py::value_error("metadata view exceeds positive signed 64-bit geometry");
        return a * b;
    }

    static ViewGeometry
    checked_geometry(const std::vector<int64_t> &shape, const std::vector<int64_t> &strides) {
        if (shape.empty() || shape.size() != strides.size())
            throw py::value_error("metadata view requires matching nonempty shape and strides");
        ViewGeometry result{1, 1};
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] <= 0 || strides[i] < 0)
                throw py::value_error("metadata view geometry requires positive extents and nonnegative strides");
            result.volume      = checked_multiply(result.volume, shape[i]);
            const int64_t term = checked_multiply(shape[i] - 1, strides[i]);
            if (result.storage_span > std::numeric_limits<int64_t>::max() - term)
                throw py::value_error("metadata view exceeds signed 64-bit storage span");
            result.storage_span += term;
        }
        return result;
    }

    std::vector<int64_t>
    view_strides() const {
        if (!operand_.stride.empty()) return operand_.stride;
        std::vector<int64_t> dense(operand_.shape.size());
        int64_t pitch = 1;
        for (size_t i = operand_.shape.size(); i-- > 0;) {
            dense[i] = pitch;
            if (operand_.shape[i] <= 0) throw py::value_error("metadata view requires positive extents");
            pitch = checked_multiply(pitch, operand_.shape[i]);
        }
        return dense;
    }

    ViewGeometry
    source_geometry() const {
        // The normal pack already has strides; do not copy that vector just
        // to inspect it. Only compact producer metadata needs dense expansion.
        if (!operand_.stride.empty()) return checked_geometry(operand_.shape, operand_.stride);
        return checked_geometry(operand_.shape, view_strides());
    }

    OperandBuffer *
    make_metadata_view(const std::vector<int64_t> &shape,
                       const std::vector<int64_t> &strides,
                       ViewGeometry source) const {
        const auto target   = checked_geometry(shape, strides);
        const int64_t bytes = element_size();
        if (bytes <= 0) throw py::value_error("metadata view requires a valid element width");
        if (source.storage_span > std::numeric_limits<int64_t>::max() / bytes ||
            target.storage_span > std::numeric_limits<int64_t>::max() / bytes)
            throw py::value_error("metadata view exceeds signed 64-bit byte span");
        if (target.volume != source.volume || target.storage_span > source.storage_span ||
            (operand_.observed_bytes >= 0 && target.storage_span > operand_.observed_bytes / bytes))
            throw py::value_error("metadata view exceeds original operand storage or changes element count");
        Operand out = operand_;
        out.shape   = shape;
        out.stride  = strides;
        out.ndim    = static_cast<int32_t>(shape.size());
        return new OperandBuffer(std::move(out), tensor_.device.device_id);
    }

    Operand operand_;  // owns the shape/stride storage the DLTensor points into
    DLTensor tensor_{};
};

namespace {

int
buffer_dltensor_from_py_object(void *py_object, DLTensor *out) {
    auto *operand = py::cast<OperandBuffer *>(py::handle(static_cast<PyObject *>(py_object)));
    *out          = operand->tensor();
    return 0;
}

int
buffer_managed_from_py_object(void *py_object, DLManagedTensorVersioned **out) {
    auto *operand = py::cast<OperandBuffer *>(py::handle(static_cast<PyObject *>(py_object)));
    // A managed tensor is the form a consumer is allowed to OUTLIVE the
    // producer with, so it cannot point at the operand's vectors: the shape and
    // stride are copied and owned here, and the deleter frees them.
    struct Managed {
        DLManagedTensorVersioned versioned;
        std::vector<int64_t> shape;
        std::vector<int64_t> stride;
    };
    auto *owned = new Managed{
        {}, operand->shape(), operand->tensor().strides == nullptr ? std::vector<int64_t>() : operand->stride()};
    auto &tensor = owned->versioned.dl_tensor;
    tensor       = operand->tensor();
    tensor.shape = owned->shape.empty() ? nullptr : owned->shape.data();
    // a operand with no stride array is dense, and DLPack spells that as null
    tensor.strides                 = owned->stride.empty() ? nullptr : owned->stride.data();
    owned->versioned.version.major = DLPACK_MAJOR_VERSION;
    owned->versioned.version.minor = DLPACK_MINOR_VERSION;
    owned->versioned.manager_ctx   = owned;
    owned->versioned.deleter = [](DLManagedTensorVersioned *self) { delete static_cast<Managed *>(self->manager_ctx); };
    *out                     = &owned->versioned;
    return 0;
}

int
buffer_allocator(DLTensor *,
                 DLManagedTensorVersioned **,
                 void *error_ctx,
                 void (*set_error)(void *, const char *, const char *)) {
    set_error(error_ctx, "NotImplementedError", "a variant-pack operand views the caller's memory; it never allocates");
    return -1;
}

int
buffer_to_py_object(DLManagedTensorVersioned *, void **) {
    PyErr_SetString(PyExc_NotImplementedError, "a variant-pack operand is not an importer");
    return -1;
}

// The graph launches on the stream its handle carries, which execute() passes
// explicitly. Reporting no producer stream is what tells a consumer to use the
// one it was given rather than going looking for ours.
int
buffer_current_work_stream(DLDeviceType, int32_t, void **out_stream) {
    *out_stream = nullptr;
    return 0;
}

DLPackExchangeAPI &
buffer_exchange_api() {
    static DLPackExchangeAPI api = [] {
        DLPackExchangeAPI table{};
        table.header.version.major                  = DLPACK_MAJOR_VERSION;
        table.header.version.minor                  = DLPACK_MINOR_VERSION;
        table.header.prev_api                       = nullptr;
        table.managed_tensor_allocator              = buffer_allocator;
        table.managed_tensor_from_py_object_no_sync = buffer_managed_from_py_object;
        table.managed_tensor_to_py_object_no_sync   = buffer_to_py_object;
        table.dltensor_from_py_object_no_sync       = buffer_dltensor_from_py_object;
        table.current_work_stream                   = buffer_current_work_stream;
        return table;
    }();
    return api;
}

}  // namespace

struct OrderedGeometry {
    std::vector<int64_t> input_uids;
    std::vector<int64_t> input_at_slot;
    BindingOverrides overrides;
    std::vector<size_t> override_slots;
    std::vector<std::vector<int64_t>> storage_shapes;
    std::vector<std::vector<int64_t>> storage_strides;
};

class VariantPackNative {
   public:
    explicit VariantPackNative(size_t n) : operands_(n), pointers_(n, nullptr) {}

    std::shared_ptr<const OrderedGeometry> ordered_geometry;

    // Fill one operand from the caller's buffer. False means its type does not
    // implement the exchange protocol and python must describe it instead.
    bool
    read_operand(size_t index, py::handle buffer) {
        return read_operand_of(index, buffer, -1);
    }

    // ``uid`` (or -1) names the operand in a refusal.
    bool
    read_operand_of(size_t index, py::handle buffer, int64_t uid) {
        Operand &operand          = operands_.at(index);
        const ExchangeEntry entry = exchange_entry_for(buffer.ptr());
        DLPackExchangeAPI *api    = entry.api;
        if (api == nullptr || api->dltensor_from_py_object_no_sync == nullptr) return false;
        DLTensor t{};
        if (api->dltensor_from_py_object_no_sync(buffer.ptr(), &t) != 0) throw py::python_error();
        refuse_lazy_bits(entry, buffer.ptr(), t.dtype, uid, index);
        operand.data  = static_cast<char *>(t.data) + t.byte_offset;
        operand.ndim  = t.ndim;
        operand.dtype = t.dtype;
        operand.shape.assign(t.shape, t.shape + t.ndim);
        if (t.strides != nullptr) {
            operand.stride.assign(t.strides, t.strides + t.ndim);
        } else {
            operand.stride.clear();
        }
        operand.filled = true;
        {
            // A span that does not fit is no evidence of capacity: report none.
            int64_t elems = 0, bytes = 0;
            const bool fits =
                forward_span_of(operand.shape, operand.stride, elems) && packed_bytes_of(elems, t.dtype, bytes);
            operand.observed_bytes = fits ? bytes : 0;
            // A view a pack handed out holds no more than the producer it was read from.
            if (api->dltensor_from_py_object_no_sync == buffer_dltensor_from_py_object) {
                const int64_t held = py::cast<OperandBuffer *>(buffer)->producer_bytes();
                if (held >= 0) operand.observed_bytes = std::min(operand.observed_bytes, held);
            }
        }
        operand.observed_device_type = static_cast<int32_t>(t.device.device_type);
        operand.observed_device_id   = t.device.device_id;
        record_observed_layout(operand);
        if (api->dltensor_from_py_object_no_sync == buffer_dltensor_from_py_object) {
            const auto *view = py::cast<OperandBuffer *>(buffer);
            if (view->producer_contiguous() >= 0) operand.observed_numel = view->producer_numel();
            if (view->producer_contiguous() == 0) operand.observed_contiguous = 0;
        }
        pointers_[index] = operand.data;
        return true;
    }

    // Every operand in one call. Returns the indices whose producer has no vtable,
    // for python to describe and report back through set_operand -- crossing the
    // binding once per pack rather than once per operand is 2.53 us against
    // 1.0 for eight. A None entry is a operand the caller did not fill.
    // A uid the map does not carry is left unfilled rather than refused: whether
    // that is the caller's mistake or an optional port depends on the graph,
    // which python knows and this does not.
    std::vector<size_t>
    read_from(const py::dict &uid_to_data, const std::vector<int64_t> &uids) {
        std::vector<size_t> unread;
        const size_t n = uids.size();
        for (size_t i = 0; i < n && i < operands_.size(); i++) {
            PyObject *buffer = PyDict_GetItem(uid_to_data.ptr(), py::int_(uids[i]).ptr());
            if (buffer == nullptr || buffer == Py_None) {
                skip_operand(i);
            } else if (!read_operand_of(i, py::handle(buffer), uids[i])) {
                unread.push_back(i);
            }
        }
        return unread;
    }

    // The first operand no one filled, or -1.
    int64_t
    first_unfilled() const {
        for (size_t i = 0; i < operands_.size(); i++) {
            if (!operands_[i].filled) return static_cast<int64_t>(i);
        }
        return -1;
    }

    // The fallback: python read the buffer its own way and reports the result.
    void
    set_operand(size_t index,
                int64_t ptr,
                std::vector<int64_t> shape,
                std::vector<int64_t> stride,
                int dtype_code,
                int dtype_bits,
                int dtype_lanes          = 1,
                int64_t observed_bytes   = -1,
                int observed_device_type = -1,
                int observed_device_id   = -1) {
        Operand &operand             = operands_.at(index);
        operand.observed_bytes       = observed_bytes;
        operand.observed_device_type = observed_device_type;
        operand.observed_device_id   = observed_device_id;
        operand.data                 = reinterpret_cast<void *>(ptr);
        operand.ndim                 = static_cast<int32_t>(shape.size());
        operand.dtype                = DLDataType{
            static_cast<uint8_t>(dtype_code), static_cast<uint8_t>(dtype_bits), static_cast<uint16_t>(dtype_lanes)};
        operand.shape  = std::move(shape);
        operand.stride = std::move(stride);
        if (observed_bytes >= 0) {
            record_observed_layout(operand);
        } else {
            operand.observed_numel      = -1;
            operand.observed_contiguous = -1;
        }
        operand.filled   = true;
        pointers_[index] = operand.data;
    }

    // Re-describe a operand at the shape this execute runs, keeping its buffer.
    // Applying override_shapes here rather than in an engine is what keeps the
    // two paths answering the same question: an engine that reads the pack
    // honours the override without knowing the concept exists. The override
    // describes the DECLARED tensor at another size, so the slot takes the
    // declared dtype too when the buffer's slots are as wide (dtype_bits > 0
    // names it; FlashInfer binds fp4 and fp8 blocks as uint8).
    void
    override_operand(size_t index,
                     std::vector<int64_t> shape,
                     std::vector<int64_t> stride,
                     int dtype_code  = 0,
                     int dtype_bits  = 0,
                     int dtype_lanes = 1) {
        Operand &operand = operands_.at(index);
        if (!operand.filled) {
            throw py::value_error(
                ("variant-pack operand " + std::to_string(index) + " has no buffer to re-describe").c_str());
        }
        if (dtype_bits > 0) {
            const int64_t own_bytes  = whole_slot_bytes(operand.dtype);
            const int64_t want_bytes = (static_cast<int64_t>(dtype_bits) * dtype_lanes + 7) / 8;
            if (own_bytes > 0 && own_bytes == want_bytes) {
                operand.dtype = DLDataType{static_cast<uint8_t>(dtype_code),
                                           static_cast<uint8_t>(dtype_bits),
                                           static_cast<uint16_t>(dtype_lanes)};
            }
        }
        // ndim comes from the shape and the stride array is read ndim deep, and
        // this is the one place the two arrive from different lists.
        if (shape.size() != stride.size()) {
            throw py::value_error(("override shape and stride must have the same rank; got " +
                                   std::to_string(shape.size()) + " and " + std::to_string(stride.size()) +
                                   " for operand " + std::to_string(index))
                                      .c_str());
        }
        operand.ndim   = static_cast<int32_t>(shape.size());
        operand.shape  = std::move(shape);
        operand.stride = std::move(stride);
    }

    // Every execute-time override in one crossing (_pygraph._normalize): per slot the
    // override's element geometry becomes storage-slot geometry (fp4 packing), is
    // re-expressed in the buffer's own axis order, and is applied like override_operand
    // with the declared dtype.
    void
    override_many(const DeclaredLayout &declared,
                  const std::vector<size_t> &indices,
                  std::vector<std::vector<int64_t>> shapes,
                  std::vector<std::vector<int64_t>> strides) {
        if (shapes.size() != indices.size() || strides.size() != indices.size()) {
            throw py::value_error("override_many: indices, shapes and strides must have the same length");
        }
        const auto &slots = declared.slots();
        for (size_t j = 0; j < indices.size(); j++) {
            const size_t i = indices[j];
            if (i >= operands_.size())
                throw py::index_error(("override_many: slot " + std::to_string(i) + " out of range").c_str());
            const DLDataType dtype      = i < slots.size() ? slots[i].dtype : DLDataType{0, 0, 1};
            const bool fp4              = dtype.bits == 4 && dtype.lanes == 2;
            std::vector<int64_t> shape  = std::move(shapes[j]);
            std::vector<int64_t> stride = std::move(strides[j]);
            if (shape.size() != stride.size() && !stride.empty()) {
                throw py::value_error(("override shape and stride must have the same rank; got " +
                                       std::to_string(shape.size()) + " and " + std::to_string(stride.size()) +
                                       " for operand " + std::to_string(i))
                                          .c_str());
            }
            if (!storage_geometry_of(shape, stride, fp4)) {
                std::string geom;
                for (size_t d = 0; d < shape.size(); d++) geom += (d ? ", " : "") + std::to_string(shape[d]);
                throw py::value_error(("override_shapes for operand " + std::to_string(i) +
                                       ": an fp4 tensor packs two elements per storage slot, so its unit-stride extent "
                                       "must be even; got (" +
                                       geom + ")")
                                          .c_str());
            }
            Operand &operand = operands_[i];
            if (!operand.filled) {
                throw py::value_error(
                    ("variant-pack operand " + std::to_string(i) + " has no buffer to re-describe").c_str());
            }
            override_storage(i, std::move(shape), std::move(stride), dtype);
        }
    }

    void
    override_storage(size_t i, std::vector<int64_t> shape, std::vector<int64_t> stride, DLDataType dtype) {
        const auto &operand = operands_.at(i);
        if (!operand.filled)
            throw py::value_error(
                ("variant-pack operand " + std::to_string(i) + " has no buffer to re-describe").c_str());
        // Axis order remains a property of THIS producer, never of a cached call.
        const auto reference = operand.stride.empty() ? dense_stride_of(operand.shape) : operand.stride;
        in_axis_order_of(shape, stride, reference);
        override_operand(i, std::move(shape), std::move(stride), dtype.code, dtype.bits, dtype.lanes);
    }

    void
    skip_operand(size_t index) {
        operands_.at(index).filled = false;
        pointers_[index]           = nullptr;
    }

    // The declaration is the contract (see _pygraph._normalize). For a filled
    // operand that has one: OTHER extents that are one dense run of slots and
    // cover the declared bytes are re-described AS the declaration, dtype
    // included (a byte blob covering a bf16 output becomes that output; what a
    // bare address gets). The declared extents keep the caller's strides, and
    // take the declared dtype when the slots are as wide (FlashInfer binds fp4
    // and fp8 blocks as uint8; the backend reads a pointer and never knew). A
    // strided view of other extents, or a buffer too small, keeps its own
    // description entirely. `skip` names the slots already described from the
    // graph (a bare address). Returns the indices whose extents were re-described.
    std::vector<size_t>
    describe_from(const DeclaredLayout &declared, const std::vector<size_t> &skip) {
        std::vector<size_t> described;
        const auto &slots = declared.slots();
        for (size_t i = 0; i < operands_.size() && i < slots.size(); i++) {
            const DeclaredLayout::Slot &want = slots[i];
            Operand &operand                 = operands_[i];
            if (!want.present || want.slot_bytes <= 0 || !operand.filled) continue;
            if (std::find(skip.begin(), skip.end(), i) != skip.end()) continue;
            // BYTES, not slots: a uint8 view spanning as many slots as a bf16
            // declaration covers half its bytes. A width the producer did not
            // spell (bits == 0) never qualifies.
            const int64_t own_bytes = whole_slot_bytes(operand.dtype);
            if (own_bytes <= 0) continue;
            if (want.preserve_extent) {
                if (own_bytes == want.slot_bytes && want.dtype.bits > 0) operand.dtype = want.dtype;
                if (want.shape.size() == 3 && operand.shape.size() != 3) {
                    int64_t elements      = 0;
                    const int64_t batches = want.shape[0];
                    if (checked_numel_of(operand.shape, elements) && operand_contiguous(i) && batches > 0 &&
                        elements % batches == 0) {
                        const int64_t per_batch = elements / batches;
                        operand.ndim            = 3;
                        operand.shape           = {batches, per_batch, 1};
                        operand.stride          = {per_batch, 1, 1};
                    }
                }
                continue;
            }
            if (operand.shape == want.shape) {
                if (own_bytes == want.slot_bytes && want.dtype.bits > 0) operand.dtype = want.dtype;
                // Equal extents do not name the axes: with S == H a (B, S, H, D) storage slice has the shape of its
                // (B, H, S, D) declaration. A declaration spelling non-dense strides names the storage, so a buffer
                // addressing exactly its elements is read as declared, as the backend does. Under a dense
                // declaration the caller's own strides stay.
                if (own_bytes == want.slot_bytes && operand.stride != want.stride &&
                    !dense_on_extents(want.shape, want.stride)) {
                    const auto own_stride = operand.stride.empty() ? dense_stride_of(operand.shape) : operand.stride;
                    if (own_stride != want.stride &&
                        same_axes_permuted(operand.shape, own_stride, want.shape, want.stride)) {
                        operand.stride = want.stride;
                        described.push_back(i);
                    }
                }
                continue;
            }
            // A strided view of the declared elements in another axis order (K and V bound as (B, S, H, D) slices of
            // one interleaved buffer for a (B, H, S, D) declaration) is the declaration: the graph names the axes.
            if (own_bytes == want.slot_bytes && !operand.stride.empty() &&
                same_axes_permuted(operand.shape, operand.stride, want.shape, want.stride)) {
                operand.ndim   = static_cast<int32_t>(want.shape.size());
                operand.shape  = want.shape;
                operand.stride = want.stride;
                if (want.dtype.bits > 0) operand.dtype = want.dtype;
                described.push_back(i);
                continue;
            }
            int64_t own_count = 0, own_total = 0;
            if (!checked_numel_of(operand.shape, own_count) ||
                (own_count > 0 && !dense_on_any_axis_order(operand.shape, operand.stride)))
                continue;
            if (!packed_bytes_of(own_count, operand.dtype, own_total) || own_total < want.span * want.slot_bytes)
                continue;
            operand.ndim   = static_cast<int32_t>(want.shape.size());
            operand.shape  = want.shape;
            operand.stride = want.stride;
            if (want.dtype.bits > 0) operand.dtype = want.dtype;
            described.push_back(i);
        }
        return described;
    }

    bool
    all_contiguous(std::string &offender) const {
        for (size_t i = 0; i < operands_.size(); i++) {
            const Operand &operand = operands_[i];
            if (!operand.filled || operand.stride.empty()) continue;
            int64_t expect = 1;
            for (int d = operand.ndim - 1; d >= 0; d--) {
                if (operand.shape[d] != 1 && operand.stride[d] != expect) {
                    offender = std::to_string(i);
                    return false;
                }
                expect *= operand.shape[d];
            }
        }
        return true;
    }

    bool
    all_dense_layout(std::string &offender) const {
        for (size_t i = 0; i < operands_.size(); i++) {
            const Operand &operand = operands_[i];
            if (!operand.filled || operand.stride.empty()) continue;
            for (int d = operand.ndim - 1; d >= 0; d--) {
                if (operand.shape[d] == 1) continue;
                if (operand.stride[d] != 1) {
                    offender = std::to_string(i);
                    return false;
                }
                break;
            }
        }
        return true;
    }

    bool
    all_tma_layout(const std::vector<size_t> &indices, std::string &offender) const {
        for (size_t i : indices) {
            const Operand &operand = operands_.at(i);
            if (!operand.filled || operand.ndim < 3) continue;
            const int64_t bytes = (static_cast<int64_t>(operand.dtype.bits) * operand.dtype.lanes) / 8;
            if (bytes <= 0 || 16 % bytes != 0) continue;
            bool aligned    = reinterpret_cast<uintptr_t>(operand.data) % 16 == 0;
            int64_t compact = 1;
            for (int d = operand.ndim - 1; aligned && d >= 0; d--) {
                const int64_t stride = operand.stride.empty() ? compact : operand.stride[d];
                if (d < operand.ndim - 1 && operand.shape[d] != 1 && stride % (16 / bytes) != 0) aligned = false;
                compact *= operand.shape[d];
            }
            if (!aligned) {
                offender = std::to_string(i);
                return false;
            }
        }
        return true;
    }

    bool
    operand_contiguous(size_t index) const {
        const Operand &operand = operands_.at(index);
        if (!operand.filled || operand.stride.empty()) return true;
        int64_t expect = 1;
        for (int d = operand.ndim - 1; d >= 0; d--) {
            if (operand.shape[d] != 1 && operand.stride[d] != expect) return false;
            expect *= operand.shape[d];
        }
        return true;
    }

    bool
    is_filled(size_t index) const {
        return operands_.at(index).filled;
    }

    int64_t
    pointer(size_t index) const {
        return reinterpret_cast<int64_t>(pointers_.at(index));
    }

    NativeOperandView
    native_view(size_t index) const {
        const auto &operand = operands_.at(index);
        return {reinterpret_cast<int64_t>(operand.data),
                operand.dtype,
                operand.observed_bytes,
                operand.observed_device_type,
                operand.observed_device_id,
                operand.filled,
                operand.shape,
                operand.stride,
                operand.observed_numel,
                operand.observed_contiguous};
    }

    // The producer's guaranteed span in BYTES (-1 unknown) and DLPack (device_type, device_id) (-1, -1 unknown).
    int64_t
    observed_bytes(size_t index) const {
        return operands_.at(index).observed_bytes;
    }

    int64_t
    observed_numel(size_t index) const {
        return operands_.at(index).observed_numel;
    }

    // Build the consumer's immutable records in one native crossing, without
    // a second observation/validation path.
    // Effective dtype/geometry and observed producer span/device remain separate.
    py::list
    facts_as(const std::vector<size_t> &indices, const py::object &constructor, const py::dict &dtype_names) const {
        py::list out;
        const py::str unknown_dtype("");
        for (size_t i = 0; i < indices.size(); ++i) {
            const size_t index     = indices[i];
            const Operand &operand = operands_.at(index);
            py::list shape;
            for (size_t d = 0; d < operand.shape.size(); ++d) shape.append(py::int_(operand.shape[d]));

            py::list strides;
            for (size_t d = 0; d < (operand.stride.empty() ? operand.shape.size() : operand.stride.size()); ++d)
                strides.append(py::none());
            write_effective_strides(operand, [&strides](size_t d, int64_t value) { strides[d] = py::int_(value); });
            const auto dtype_key =
                py::make_tuple(static_cast<int>(operand.dtype.code), static_cast<int>(operand.dtype.bits));
            PyObject *dtype = PyDict_GetItem(dtype_names.ptr(), dtype_key.ptr());
            // Match the facts consumer: producer bytes in the EFFECTIVE element width.
            const int64_t width = std::max<int64_t>(1, (static_cast<int64_t>(operand.dtype.bits) + 7) / 8);
            const int64_t span  = operand.observed_bytes < 0 ? -1 : operand.observed_bytes / width;
            out.append(constructor(reinterpret_cast<int64_t>(pointers_.at(index)),
                                   dtype == nullptr ? py::object(unknown_dtype) : py::borrow<py::object>(dtype),
                                   py::make_tuple(operand.observed_device_type, operand.observed_device_id),
                                   span,
                                   py::tuple(shape),
                                   py::tuple(strides)));
        }
        return out;
    }

    std::pair<int32_t, int32_t>
    observed_device(size_t index) const {
        const Operand &operand = operands_.at(index);
        return {operand.observed_device_type, operand.observed_device_id};
    }

    std::vector<int64_t>
    shape(size_t index) const {
        return operands_.at(index).shape;
    }

    std::vector<int64_t>
    stride(size_t index) const {
        const Operand &operand = operands_.at(index);
        if (!operand.stride.empty()) return operand.stride;
        std::vector<int64_t> dense(operand.ndim, 1);
        write_effective_strides(operand, [&dense](size_t d, int64_t value) { dense[d] = value; });
        return dense;
    }

    py::tuple
    dtype(size_t index) const {
        const Operand &operand = operands_.at(index);
        return py::make_tuple(operand.dtype.code, operand.dtype.bits);
    }

    // The address the backend's variant pack reads: a contiguous void*[] in
    // operand order, so it goes to _execute_with_raw_ptrs with no copy.
    int64_t
    pointer_array(void) const {
        return reinterpret_cast<int64_t>(pointers_.data());
    }

    void **
    pointers() const {
        return const_cast<void **>(pointers_.data());
    }

    size_t
    size(void) const {
        return operands_.size();
    }

    // Every requested operand in one crossing, for an engine binding a whole node.
    std::vector<OperandBuffer *>
    operands(const std::vector<size_t> &indices, int32_t device_id) const {
        std::vector<OperandBuffer *> out;
        out.reserve(indices.size());
        for (size_t index : indices) out.push_back(operand(index, device_id));
        return out;
    }

    OperandBuffer *
    operand(size_t index, int32_t device_id) const {
        const Operand &operand = operands_.at(index);
        if (!operand.filled)
            throw py::value_error(
                ("variant-pack operand " + std::to_string(index) + " was not filled by the caller").c_str());
        return new OperandBuffer(operand, device_id);
    }

   private:
    std::vector<Operand> operands_;
    std::vector<void *> pointers_;
};

std::vector<NativeOperandView>
read_native_operand_views(py::handle object, const std::vector<int64_t> &indices) {
    const auto &pack = py::cast<const VariantPackNative &>(object);
    std::vector<NativeOperandView> views;
    views.reserve(indices.size());
    for (int64_t index : indices) {
        if (index < -1 || index >= static_cast<int64_t>(pack.size())) {
            throw py::index_error("native operand index out of range");
        }
        views.push_back(index == -1 ? NativeOperandView{} : pack.native_view(static_cast<size_t>(index)));
    }
    return views;
}

// Observe standalone operands through the SAME producer protocol as graph
// normalization. A fresh pack owns the metadata for each invocation; only
// producers without the exchange API take the existing Python observation path.
py::tuple
read_native_buffer_sequence(const py::sequence &buffers) {
    auto pack = std::make_unique<VariantPackNative>(py::len(buffers));
    std::vector<size_t> unread;
    for (size_t i = 0; i < static_cast<size_t>(py::len(buffers)); ++i) {
        auto buffer = buffers[i];
        if (!buffer.is_none() && !pack->read_operand(i, buffer)) unread.push_back(i);
    }
    return py::make_tuple(py::cast(std::move(pack)), unread);
}

// Metadata already observed by a Python adapter (including caller-workspace
// slices). Import the complete pack in one crossing, preserving each producer's
// span separately from its effective geometry. No buffer is read or retained.
std::unique_ptr<VariantPackNative>
native_pack_from_facts(const py::dict &facts,
                       const py::sequence &roles,
                       const py::dict &dtypes,
                       const py::dict &itemsize) {
    const auto names = py::tuple(roles);
    const auto count = names.size();
    auto pack        = std::make_unique<VariantPackNative>(count);
    for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
        auto role = names[i];
        if (!facts.contains(role) || facts[role].is_none()) continue;
        auto fact = py::cast<py::tuple>(facts[role]);
        if (fact.size() != 6)
            throw py::value_error("buffer facts require pointer, dtype, device, span, shape and strides");
        const auto dtype = fact[1];
        const auto type  = dtypes.contains(dtype) ? py::cast<py::tuple>(dtypes[dtype]) : py::make_tuple(0, 0);
        const auto width = itemsize.contains(dtype) ? py::cast<int64_t>(itemsize[dtype]) : 1;
        const auto span  = py::cast<int64_t>(fact[3]);
        if (width <= 0 || (span >= 0 && span > std::numeric_limits<int64_t>::max() / width))
            throw py::value_error("observed storage bytes must fit in int64");
        const auto device = py::cast<py::tuple>(fact[2]);
        if (device.size() != 2) throw py::value_error("buffer facts require device type and ordinal");
        pack->set_operand(i,
                          py::cast<int64_t>(fact[0]),
                          py::cast<std::vector<int64_t>>(fact[4]),
                          py::cast<std::vector<int64_t>>(fact[5]),
                          py::cast<int>(type[0]),
                          py::cast<int>(type[1]),
                          1,
                          span < 0 ? -1 : span * width,
                          py::cast<int>(device[0]),
                          py::cast<int>(device[1]));
    }
    return pack;
}

NativeExecutionBindings
read_native_execution_bindings(py::handle object) {
    const auto &pack = py::cast<const VariantPackNative &>(object);
    if (!pack.ordered_geometry) throw py::value_error("Expected an ordered execution pack");
    return {pack.pointers(), pack.size(), pack.ordered_geometry->overrides};
}

// A operand over memory that is not a caller operand: the regions a plan carves
// out of the workspace. Same type, so a kernel is handed one kind of buffer
// whether it came from the caller or from the workspace, and both are read
// through the exchange vtable rather than a per-call capsule.
OperandBuffer *
make_operand_buffer(int64_t ptr,
                    std::vector<int64_t> shape,
                    int dtype_code,
                    int dtype_bits,
                    int32_t device_id,
                    std::vector<int64_t> strides) {
    if (!strides.empty() && strides.size() != shape.size())
        throw py::value_error("make_operand_buffer: strides must be empty (dense) or one per shape extent");
    Operand operand;
    operand.data   = reinterpret_cast<void *>(ptr);
    operand.ndim   = static_cast<int32_t>(shape.size());
    operand.dtype  = DLDataType{static_cast<uint8_t>(dtype_code), static_cast<uint8_t>(dtype_bits), 1};
    operand.shape  = std::move(shape);
    operand.stride = std::move(strides);  // empty: a carve is dense by construction
    operand.filled = true;
    return new OperandBuffer(std::move(operand), device_id);
}

// (pointer, bytes) for a buffer that publishes the vtable, else None. The
// workspace has no uid and no operand, but an engine still bounds-checks its
// carves against it.
py::object
read_buffer_extent_with_device(py::handle buffer, DLDevice *device) {
    DLPackExchangeAPI *api = exchange_api_for(buffer.ptr());
    if (api == nullptr || api->dltensor_from_py_object_no_sync == nullptr) return py::none();
    DLTensor t{};
    if (api->dltensor_from_py_object_no_sync(buffer.ptr(), &t) != 0) throw py::python_error();
    // A byte count is only a byte RANGE when the buffer is dense; a carve
    // bounds-checked against a strided one would write outside the allocation.
    if (!is_dense(t)) return py::none();
    // A buffer whose bytes cannot be counted holds none.
    int64_t numel = 0, bytes = 0;
    const std::vector<int64_t> shape(t.shape, t.shape + t.ndim);
    if (!checked_numel_of(shape, numel) || !packed_bytes_of(numel, t.dtype, bytes)) bytes = 0;
    if (device) *device = t.device;
    return py::make_tuple(reinterpret_cast<int64_t>(static_cast<char *>(t.data) + t.byte_offset), bytes);
}

py::object
read_buffer_extent(py::handle buffer) {
    return read_buffer_extent_with_device(buffer, nullptr);
}

// The graph owns this provider-independent schema. It retains no caller
// buffers, addresses, stream, or plan. Only graph-owned scalar default bytes
// are copied here; explicit bindings and observations remain per call.
// Only the most recent metadata snapshot is cached. In-flight packs own their
// immutable snapshot, so re-entry cannot change an earlier call's overrides.
class OrderedBindingSchema {
    std::vector<int64_t> uids_;
    DeclaredLayout declared_;
    bool strict_;
    struct ScalarDefault {
        size_t slot;
        int code;
        int bits;
        alignas(8) unsigned char value[8]{};
    };
    std::vector<ScalarDefault> defaults_;
    std::shared_ptr<const OrderedGeometry> cached_;

    void
    fill_defaults(VariantPackNative &pack, const std::vector<size_t> &unread = {}) const {
        for (auto const &value : defaults_) {
            if (pack.is_filled(value.slot) || std::find(unread.begin(), unread.end(), value.slot) != unread.end())
                continue;
            auto const &declared = declared_.slots()[value.slot];
            pack.set_operand(value.slot,
                             reinterpret_cast<int64_t>(value.value),
                             declared.present ? declared.shape : std::vector<int64_t>{1, 1, 1, 1},
                             declared.present ? declared.stride : std::vector<int64_t>{1, 1, 1, 1},
                             value.code,
                             value.bits,
                             1,
                             value.bits / 8,
                             kDLCPU,
                             0);
        }
    }

    static py::sequence
    sequence(py::handle object, const char *name) {
        if (!PyTuple_Check(object.ptr()) && !PyList_Check(object.ptr()))
            throw py::type_error((std::string(name) + " must be a tuple or list").c_str());
        return py::borrow<py::sequence>(object);
    }

    static bool
    same_vector(py::handle object, const std::vector<int64_t> &values) {
        if (object.is_none()) return values.empty();
        auto input = sequence(object, "binding metadata");
        if (py::len(input) != values.size()) return false;
        for (size_t i = 0; i < values.size(); ++i)
            if (py::cast<int64_t>(input[i]) != values[i]) return false;
        return true;
    }

    static bool
    same_matrix(py::handle object, const std::vector<std::vector<int64_t>> &values) {
        if (object.is_none()) return values.empty();
        auto input = sequence(object, "override metadata");
        if (py::len(input) != values.size()) return false;
        for (size_t i = 0; i < values.size(); ++i) {
            sequence(input[i], "override geometry");
            if (!same_vector(input[i], values[i])) return false;
        }
        return true;
    }

    static std::vector<std::vector<int64_t>>
    matrix(py::handle object, const char *name) {
        auto rows = sequence(object, name);
        std::vector<std::vector<int64_t>> result;
        result.reserve(py::len(rows));
        for (auto row : rows) result.push_back(py::cast<std::vector<int64_t>>(sequence(row, "override geometry")));
        return result;
    }

    size_t
    slot(int64_t uid) const {
        auto found = std::lower_bound(uids_.begin(), uids_.end(), uid);
        if (found == uids_.end() || *found != uid)
            throw py::value_error(("tensor uid " + std::to_string(uid) + " is not an operand of this graph").c_str());
        return static_cast<size_t>(found - uids_.begin());
    }

    std::shared_ptr<const OrderedGeometry>
    geometry(py::handle input_uids, py::handle override_uids, py::handle shapes, py::handle strides) {
        const auto supplied = !override_uids.is_none() + !shapes.is_none() + !strides.is_none();
        if (supplied != 0 && supplied != 3)
            throw py::value_error("Override uids, shapes and strides must be supplied together");
        // Integer conversion can invoke __index__ and re-enter this schema.
        // Keep the compared snapshot alive, and return that same snapshot even
        // if a nested call replaces the cache while a comparison is in flight.
        const auto cached = cached_;
        if (cached && same_vector(input_uids, cached->input_uids) &&
            same_vector(override_uids, cached->overrides.uids) && same_matrix(shapes, cached->overrides.shapes) &&
            same_matrix(strides, cached->overrides.strides))
            return cached;
        auto next        = std::make_shared<OrderedGeometry>();
        next->input_uids = py::cast<std::vector<int64_t>>(sequence(input_uids, "tensor_uids"));
        next->input_at_slot.assign(uids_.size(), -1);
        std::unordered_set<int64_t> supplied_uids;
        for (size_t i = 0; i < next->input_uids.size(); ++i) {
            const auto uid = next->input_uids[i];
            if (!supplied_uids.insert(uid).second) throw py::value_error("Duplicate tensor uid");
            const auto found = std::lower_bound(uids_.begin(), uids_.end(), uid);
            // Mapping execute only reads required slots. Extra bindings (even
            // virtual/embedded constants) must be equally harmless here.
            if (found != uids_.end() && *found == uid)
                next->input_at_slot[static_cast<size_t>(found - uids_.begin())] = static_cast<int64_t>(i);
        }
        auto &overrides = next->overrides;
        if (!override_uids.is_none())
            overrides.uids = py::cast<std::vector<int64_t>>(sequence(override_uids, "override_uids"));
        if (!shapes.is_none()) overrides.shapes = matrix(shapes, "override_shapes");
        if (!strides.is_none()) overrides.strides = matrix(strides, "override_strides");
        if (overrides.uids.size() != overrides.shapes.size() || overrides.uids.size() != overrides.strides.size())
            throw py::value_error("Override uid/shape/stride lengths must agree");
        for (size_t j = 0; j < overrides.uids.size(); ++j) {
            auto at = slot(overrides.uids[j]);
            if (std::find(next->override_slots.begin(), next->override_slots.end(), at) != next->override_slots.end())
                throw py::value_error("Duplicate override uid");
            auto shape  = overrides.shapes[j];
            auto stride = overrides.strides[j];
            if (!stride.empty() && shape.size() != stride.size())
                throw py::value_error("Override shape and stride ranks must agree");
            for (auto dim : shape)
                if (dim < 0) throw py::value_error("Override extents must be nonnegative");
            for (auto value : stride)
                if (value < 0) throw py::value_error("Override strides must be nonnegative");
            int64_t elements = 1;
            int64_t span     = 1;
            const auto limit = std::numeric_limits<int64_t>::max();
            for (size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] && elements > limit / shape[d])
                    throw py::value_error("Override element count overflows int64");
                elements *= shape[d];
                if (!stride.empty() && shape[d] > 0) {
                    if (stride[d] && shape[d] - 1 > (limit - span) / stride[d])
                        throw py::value_error("Override storage span overflows int64");
                    span += (shape[d] - 1) * stride[d];
                }
            }
            if (stride.empty()) {
                int64_t tail = 1;
                for (auto dim = shape.rbegin(); dim != shape.rend(); ++dim) {
                    if (*dim && tail > limit / *dim) throw py::value_error("Override dense strides overflow int64");
                    tail *= *dim;
                }
            }
            auto dtype = declared_.slots()[at].dtype;
            if (!storage_geometry_of(shape, stride, dtype.bits == 4 && dtype.lanes == 2))
                throw py::value_error("Override geometry cannot describe the packed storage slots");
            next->override_slots.push_back(at);
            next->storage_shapes.push_back(std::move(shape));
            next->storage_strides.push_back(std::move(stride));
        }
        cached_ = next;
        return next;
    }

   public:
    OrderedBindingSchema(std::vector<int64_t> uids,
                         const DeclaredLayout &declared,
                         bool strict,
                         const py::dict &defaults)
        : uids_(std::move(uids)), declared_(declared), strict_(strict) {
        if (uids_.size() != declared_.size() || !std::is_sorted(uids_.begin(), uids_.end()) ||
            std::adjacent_find(uids_.begin(), uids_.end()) != uids_.end())
            throw py::value_error("An ordered binding schema needs distinct sorted graph uids and their layout");
        defaults_.reserve(defaults.size());
        for (auto item : defaults) {
            auto uid = py::cast<int64_t>(item.first);
            // Workspace/replacement targets can have cached values too, but
            // they are not caller inputs and must remain internal.
            auto found = std::lower_bound(uids_.begin(), uids_.end(), uid);
            if (found == uids_.end() || *found != uid) continue;
            auto scalar = py::cast<py::tuple>(item.second);
            if (scalar.size() != 3) throw py::value_error("Invalid scalar default metadata");
            ScalarDefault value{
                static_cast<size_t>(found - uids_.begin()), py::cast<int>(scalar[0]), py::cast<int>(scalar[1])};
            auto bytes = py::cast<py::bytes>(scalar[2]);
            if (value.bits <= 0 || value.bits % 8 || bytes.size() != static_cast<size_t>(value.bits / 8) ||
                bytes.size() > sizeof(value.value))
                throw py::value_error("Invalid scalar default width");
            std::memcpy(value.value, bytes.data(), bytes.size());
            defaults_.push_back(value);
        }
    }

    std::vector<size_t>
    read_mapping(VariantPackNative &pack, const py::dict &inputs) const {
        auto unread = pack.read_from(inputs, uids_);
        fill_defaults(pack, unread);
        return unread;
    }

    std::vector<size_t>
    finish(VariantPackNative &pack, const std::vector<size_t> &from_graph) const {
        if (!pack.ordered_geometry || pack.size() != uids_.size())
            throw py::value_error("Invalid ordered execution pack");
        fill_defaults(pack);
        if (strict_) {
            auto hole = pack.first_unfilled();
            if (hole >= 0)
                throw py::value_error(
                    ("the variant pack is missing a buffer for tensor uid " + std::to_string(uids_[hole])).c_str());
        }
        auto described       = pack.describe_from(declared_, from_graph);
        const auto &geometry = *pack.ordered_geometry;
        for (size_t j = 0; j < geometry.override_slots.size(); ++j) {
            const auto at = geometry.override_slots[j];
            pack.override_storage(
                at, geometry.storage_shapes[j], geometry.storage_strides[j], declared_.slots()[at].dtype);
        }
        return described;
    }

    py::tuple
    read(py::handle buffers_object,
         py::handle input_uids,
         const py::dict &auto_bindings,
         py::handle workspace,
         py::handle override_uids,
         py::handle shapes,
         py::handle strides,
         DLDevice *workspace_device = nullptr) {
        auto buffers = sequence(buffers_object, "ordered buffers");
        auto current = geometry(input_uids, override_uids, shapes, strides);
        if (py::len(buffers) != current->input_uids.size())
            throw py::value_error("tensor_uids and ordered buffers must have the same length");
        auto pack              = std::make_unique<VariantPackNative>(uids_.size());
        pack->ordered_geometry = current;
        py::list unread;
        for (size_t i = 0; i < uids_.size(); ++i) {
            const auto source = current->input_at_slot[i];
            py::object buffer;
            if (source >= 0) {
                buffer = buffers[static_cast<size_t>(source)];
            } else if (!auto_bindings.empty()) {
                auto value = PyDict_GetItem(auto_bindings.ptr(), py::int_(uids_[i]).ptr());
                if (value) buffer = py::borrow<py::object>(value);
            }
            if (buffer && !buffer.is_none() && !pack->read_operand_of(i, buffer, uids_[i]))
                unread.append(py::make_tuple(i, buffer));
        }
        std::vector<size_t> described;
        if (unread.empty()) described = finish(*pack, {});
        auto extent = workspace.is_none() ? py::cast<py::object>(py::make_tuple(0, 0))
                                          : read_buffer_extent_with_device(workspace, workspace_device);
        return py::make_tuple(py::cast(std::move(pack)), unread, std::move(extent), described);
    }
};

py::tuple
read_ordered_binding(py::handle schema,
                     py::handle buffers,
                     py::handle tensor_uids,
                     const py::dict &auto_bindings,
                     py::handle workspace,
                     py::handle override_uids,
                     py::handle override_shapes,
                     py::handle override_strides,
                     DLDevice *workspace_device) {
    return py::cast<OrderedBindingSchema &>(schema).read(buffers,
                                                         tensor_uids,
                                                         auto_bindings,
                                                         workspace,
                                                         override_uids,
                                                         override_shapes,
                                                         override_strides,
                                                         workspace_device);
}

// A workspace carve, planned once: the regions are fixed when the engine
// builds and only the base pointer arrives per execute.
class WorkspaceCarve {
   public:
    WorkspaceCarve(std::string owner, const std::vector<py::tuple> &regions) : owner_(std::move(owner)) {
        protos_.reserve(regions.size());
        offsets_.reserve(regions.size());
        ends_.reserve(regions.size());
        for (const py::tuple &region : regions) {
            if (region.size() != 4) {
                throw py::value_error("a carve region is (offset, dtype_code, dtype_bits, shape)");
            }
            int64_t offset = py::cast<int64_t>(region[0]);
            Operand proto;
            proto.dtype   = DLDataType{py::cast<uint8_t>(region[1]), py::cast<uint8_t>(region[2]), 1};
            proto.shape   = py::cast<std::vector<int64_t>>(region[3]);
            proto.ndim    = static_cast<int32_t>(proto.shape.size());
            proto.filled  = true;  // stride left empty: a carve is dense by construction
            int64_t numel = 1;
            for (int64_t extent : proto.shape) numel *= extent;
            offsets_.push_back(offset);
            ends_.push_back(offset + numel * ((proto.dtype.bits + 7) / 8));
            protos_.push_back(std::move(proto));
        }
    }

    std::vector<OperandBuffer *>
    carve(int64_t base, std::optional<int64_t> nbytes, int32_t device_id) const {
        if (nbytes && *nbytes < 0)
            throw py::value_error((owner_ + ": workspace capacity must be nonnegative or None").c_str());
        // Validate every region before creating owned views. None is the only
        // unknown capacity; a measured zero-byte view cannot hold any scratch.
        for (size_t i = 0; i < protos_.size(); i++) {
            if (nbytes && ends_[i] > *nbytes) {
                throw py::value_error((owner_ + ": workspace overrun -- region [" + std::to_string(offsets_[i]) + ", " +
                                       std::to_string(ends_[i]) + ") exceeds the " + std::to_string(*nbytes) +
                                       "-byte buffer (sizing bug)")
                                          .c_str());
            }
        }
        std::vector<OperandBuffer *> out;
        out.reserve(protos_.size());
        for (size_t i = 0; i < protos_.size(); i++) {
            Operand operand = protos_[i];
            operand.data    = reinterpret_cast<void *>(base + offsets_[i]);
            out.push_back(new OperandBuffer(std::move(operand), device_id));
        }
        return out;
    }

    size_t
    size() const {
        return protos_.size();
    }

   private:
    std::string owner_;
    std::vector<Operand> protos_;
    std::vector<int64_t> offsets_;
    std::vector<int64_t> ends_;
};

void
init_variant_pack(py::module_ &m) {
    auto operand_class = py::class_<OperandBuffer>(m, "OperandBuffer", R"(
One operand of a variant pack, as a DLPack producer.

Implements ``__dlpack_c_exchange_api__``, so a consumer reads it through the
same C function table it uses for a framework tensor rather than through a
capsule built in python.
)")
                             .def("data_ptr", &OperandBuffer::data_ptr)
                             .def_prop_ro("shape", &OperandBuffer::shape)
                             // ndim, because `__len__` is the first EXTENT and a caller
                             // reaching for a rank through getattr(.., "ndim", default)
                             // silently gets the default instead.
                             .def_prop_ro("ndim", [](const OperandBuffer &self) { return self.shape().size(); })
                             .def_prop_ro("dtype", &OperandBuffer::dtype)
                             .def_prop_ro("nbytes", &OperandBuffer::nbytes)
                             .def(
                                 "stride",
                                 [](const OperandBuffer &self, py::object dim) -> py::object {
                                     if (dim.is_none()) return py::cast(self.stride());
                                     return py::cast(self.stride_at(py::cast<int64_t>(dim)));
                                 },
                                 py::arg("dim") = py::none())
                             .def("element_size", &OperandBuffer::element_size)
                             .def("numel", &OperandBuffer::numel)
                             .def("__len__", &OperandBuffer::length)
                             .def("reshape",
                                  [](const OperandBuffer &self, py::args dims) {
                                      std::vector<int64_t> shape;
                                      if (dims.size() == 1 && py::isinstance<py::sequence>(dims[0]) &&
                                          !py::isinstance<py::int_>(dims[0])) {
                                          shape = py::cast<std::vector<int64_t>>(dims[0]);
                                      } else {
                                          for (auto d : dims) shape.push_back(py::cast<int64_t>(d));
                                      }
                                      return self.reshape(std::move(shape));
                                  })
                             .def("flatten_batch", &OperandBuffer::flatten_batch)
                             .def("storage_view", &OperandBuffer::storage_view)
                             .def("metadata_view", &OperandBuffer::metadata_view)
                             .def("permute",
                                  [](const OperandBuffer &self, py::args axes) {
                                      std::vector<int64_t> order;
                                      if (axes.size() == 1 && py::isinstance<py::sequence>(axes[0]) &&
                                          !py::isinstance<py::int_>(axes[0])) {
                                          order = py::cast<std::vector<int64_t>>(axes[0]);
                                      } else {
                                          for (auto a : axes) order.push_back(py::cast<int64_t>(a));
                                      }
                                      return self.permute(order);
                                  })
                             .def("contiguous", [](py::object self) { return self; })
                             .def("__dlpack_device__", &OperandBuffer::dlpack_device)
                             .def("__dlpack__",
                                  &OperandBuffer::dlpack,
                                  py::kw_only(),
                                  py::arg("stream")      = py::none(),
                                  py::arg("max_version") = py::none());

    // The protocol looks the attribute up on the TYPE, and a nanobind class is
    // a heap type, so it takes a plain setattr.
    py::capsule capsule(&buffer_exchange_api(), "dlpack_exchange_api");
    if (PyObject_SetAttrString(operand_class.ptr(), "__dlpack_c_exchange_api__", capsule.ptr()) < 0)
        throw py::python_error();

    m.def("make_operand_buffer",
          &make_operand_buffer,
          py::arg("ptr"),
          py::arg("shape"),
          py::arg("dtype_code"),
          py::arg("dtype_bits"),
          py::arg("device_id"),
          py::arg("strides") = std::vector<int64_t>{},
          "A DLPack producer over memory the caller did not supply -- a workspace carve.");

    m.def("_read_buffer_sequence", &read_native_buffer_sequence, py::arg("buffers"));
    m.def("_native_pack_from_facts",
          &native_pack_from_facts,
          py::arg("facts"),
          py::arg("roles"),
          py::arg("dtypes"),
          py::arg("itemsize"));

    m.def("read_buffer_extent",
          &read_buffer_extent,
          py::arg("buffer").none(),
          "(pointer, bytes) through the exchange vtable, or None when the type does not publish one.");

    py::class_<WorkspaceCarve>(m, "WorkspaceCarve", R"(
A workspace carve compiled once, at build.

Regions are ``(offset, dtype_code, dtype_bits, shape)``. Only the base pointer
arrives per execute, so ``carve`` hands back every region in one crossing
instead of one per region.
)")
        .def(py::init<std::string, std::vector<py::tuple>>(), py::arg("owner"), py::arg("regions"))
        .def("carve", &WorkspaceCarve::carve, py::arg("base"), py::arg("nbytes").none(), py::arg("device_id"))
        .def("__len__", &WorkspaceCarve::size);

    operand_class.attr("view") = operand_class.attr("reshape");

    py::class_<DeclaredLayout>(m, "DeclaredLayout", R"(
The storage-slot geometry each variant-pack slot was declared with, built once
per graph; ``VariantPackNative.describe_from`` compares a whole pack against it.
)")
        .def(py::init<size_t>())
        .def("set",
             &DeclaredLayout::set,
             py::arg("index"),
             py::arg("shape"),
             py::arg("stride"),
             py::arg("slot_bytes"),
             py::arg("dtype_code")      = 0,
             py::arg("dtype_bits")      = 0,
             py::arg("dtype_lanes")     = 1,
             py::arg("preserve_extent") = false)
        .def("set_dtype",
             &DeclaredLayout::set_dtype,
             py::arg("index"),
             py::arg("dtype_code"),
             py::arg("dtype_bits"),
             py::arg("dtype_lanes") = 1)
        .def("__len__", &DeclaredLayout::size);

    py::class_<OrderedBindingSchema>(m, "_OrderedBindingSchema")
        .def(py::init<std::vector<int64_t>, const DeclaredLayout &, bool, const py::dict &>(),
             py::arg("uids"),
             py::arg("declared"),
             py::arg("strict"),
             py::arg("defaults") = py::dict())
        .def("read_mapping", &OrderedBindingSchema::read_mapping)
        .def(
            "read",
            [](OrderedBindingSchema &schema,
               py::handle buffers,
               py::handle tensor_uids,
               const py::dict &auto_bindings,
               py::handle workspace,
               py::handle override_uids,
               py::handle override_shapes,
               py::handle override_strides) {
                return schema.read(
                    buffers, tensor_uids, auto_bindings, workspace, override_uids, override_shapes, override_strides);
            },
            py::arg("buffers"),
            py::arg("tensor_uids"),
            py::arg("auto_bindings"),
            py::arg("workspace").none(),
            py::arg("override_uids").none(),
            py::arg("override_shapes").none(),
            py::arg("override_strides").none())
        .def("finish", &OrderedBindingSchema::finish);

    py::class_<VariantPackNative>(m, "VariantPackNative", R"(
The caller's operands, held as DLTensors.

``read_operand`` returns False for a buffer whose type does not implement
``__dlpack_c_exchange_api__``; the caller describes that one itself and reports
it through ``set_operand``, so a pack mixing producers costs exactly the sum of
its parts.
)")
        .def(py::init<size_t>())
        .def("read_operand", &VariantPackNative::read_operand)
        .def("read_from", &VariantPackNative::read_from)
        .def("first_unfilled", &VariantPackNative::first_unfilled)
        .def("set_operand",
             &VariantPackNative::set_operand,
             py::arg("index"),
             py::arg("ptr"),
             py::arg("shape"),
             py::arg("stride"),
             py::arg("dtype_code"),
             py::arg("dtype_bits"),
             py::arg("dtype_lanes")          = 1,
             py::arg("observed_bytes")       = -1,
             py::arg("observed_device_type") = -1,
             py::arg("observed_device_id")   = -1)
        .def("override_operand",
             &VariantPackNative::override_operand,
             py::arg("index"),
             py::arg("shape"),
             py::arg("stride"),
             py::arg("dtype_code")  = 0,
             py::arg("dtype_bits")  = 0,
             py::arg("dtype_lanes") = 1)
        .def("override_many",
             &VariantPackNative::override_many,
             py::arg("declared"),
             py::arg("indices"),
             py::arg("shapes"),
             py::arg("strides"))
        .def("describe_from", &VariantPackNative::describe_from)
        .def("skip_operand", &VariantPackNative::skip_operand)
        .def("operand_contiguous", &VariantPackNative::operand_contiguous)
        .def("is_filled", &VariantPackNative::is_filled)
        .def("pointer", &VariantPackNative::pointer)
        .def("observed_bytes", &VariantPackNative::observed_bytes)
        .def("observed_numel", &VariantPackNative::observed_numel)
        .def("_facts_as", &VariantPackNative::facts_as)
        .def("observed_device", &VariantPackNative::observed_device)
        .def("shape", &VariantPackNative::shape)
        .def("stride", &VariantPackNative::stride)
        .def("dtype", &VariantPackNative::dtype)
        .def("operand", &VariantPackNative::operand)
        .def("operands", &VariantPackNative::operands)
        .def_prop_ro("address", &VariantPackNative::pointer_array)
        .def("__len__", &VariantPackNative::size)
        .def("all_contiguous",
             [](const VariantPackNative &self) {
                 std::string offender;
                 bool ok = self.all_contiguous(offender);
                 return py::make_tuple(ok, offender);
             })
        .def("all_dense_layout",
             [](const VariantPackNative &self) {
                 std::string offender;
                 bool ok = self.all_dense_layout(offender);
                 return py::make_tuple(ok, offender);
             })
        .def("all_tma_layout", [](const VariantPackNative &self, const std::vector<size_t> &indices) {
            std::string offender;
            bool ok = self.all_tma_layout(indices, offender);
            return py::make_tuple(ok, offender);
        });
    init_sdpa_thd_binding(m);
    init_sdpa_dense_binding(m);
    init_sdpa_bwd_binding(m);
    init_sdpa_sm80_binding(m);
    init_sdpa_sm80_thd_binding(m);
}

}  // namespace python_bindings
}  // namespace cudnn_frontend
