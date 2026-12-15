// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
constexpr char capsule[] = "flagquantum.qec.sparse_osd";
constexpr int width = 1024;
constexpr unsigned char retry = 2, outside = 3, verify = 4;
using Indices = std::vector<int>;

struct Mask {
    std::array<uint64_t, width / 64> words{};
    bool operator==(const Mask &) const = default;

    int first() const {
        for (int i = 0; i < width / 64; ++i)
            if (words[i]) return i * 64 + std::countr_zero(words[i]);
        return -1;
    }
    int last() const {
        for (int i = width / 64 - 1; i >= 0; --i)
            if (words[i]) return i * 64 + 63 - std::countl_zero(words[i]);
        return -1;
    }
    bool has(int i) const { return (words[i / 64] >> (i % 64)) & 1; }
    Mask operator^(const Mask &other) const {
        Mask result;
        for (size_t i = 0; i < words.size(); ++i)
            result.words[i] = words[i] ^ other.words[i];
        return result;
    }
};

struct Hash {
    size_t operator()(const Mask &mask) const {
        size_t h = 0;
        for (auto w : mask.words) h ^= w + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

struct Fault {
    Mask bits;
    double odds, cost;
    bool flip;
};

Indices difference(const Indices &a, const Indices &b) {
    Indices result;
    result.reserve(a.size() + b.size());
    std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(),
                                  std::back_inserter(result));
    return result;
}

// Lookup does not touch recency. Only commit fully decoded batches in
// first-occurrence order, after all ranked fallbacks have succeeded.
struct Cache {
    using Queue = std::list<std::pair<Mask, unsigned char>>;
    Queue lru;
    std::unordered_map<Mask, Queue::iterator, Hash> entries;

    void put(const Mask &key, unsigned char value, size_t limit) {
        auto it = entries.find(key);
        if (it != entries.end()) {
            it->second->second = value;
            lru.splice(lru.end(), lru, it->second);
            return;
        }
        lru.emplace_back(key, value);
        try {
            entries.emplace(key, std::prev(lru.end()));
        } catch (...) {
            lru.pop_back();
            throw;
        }
        if (lru.size() > limit) {
            entries.erase(lru.front().first);
            lru.pop_front();
        }
    }
};

struct Model {
    using Mass = std::array<double, 2>;
    Cache cache;
    Mass zero{1.0, 0.0};
    std::unordered_map<Mask, Mass, Hash> totals;
    std::array<Indices, width> distinct;
    std::vector<Fault> faults;
    std::array<Indices, width> by_bit;
    std::array<Mask, width> neighbors;
    std::unordered_map<Mask, Indices, Hash> by_mask;

    void add(Fault f) {
        int index = static_cast<int>(faults.size());
        faults.push_back(f);
        by_mask[f.bits].push_back(index);
        auto [it, inserted] = totals.try_emplace(f.bits, Mass{});
        auto &mass = it->second;
        zero[f.flip] += f.odds * mass[0];
        zero[!f.flip] += f.odds * mass[1];
        if (f.bits.first() < 0) zero[f.flip] += f.odds;
        mass[f.flip] += f.odds;
        for (size_t w = 0; w < f.bits.words.size(); ++w) {
            for (auto bits = f.bits.words[w]; bits; bits &= bits - 1) {
                int d = static_cast<int>(64 * w) + std::countr_zero(bits);
                by_bit[d].push_back(index);
                if (inserted) distinct[d].push_back(index);
                for (size_t k = 0; k < f.bits.words.size(); ++k)
                    neighbors[d].words[k] |= f.bits.words[k];
            }
        }
    }

    bool can_cover(Mask s, int count) const {
        while (count--) {
            int pivot = s.first();
            if (pivot < 0) return true;
            for (size_t i = 0; i < s.words.size(); ++i)
                s.words[i] &= ~neighbors[pivot].words[i];
        }
        return s.first() < 0;
    }

    unsigned char search(const Mask &s) const {
        int pivot = s.first();
        if (pivot < 0) return zero[1] > zero[0];
        if (!can_cover(s, 2)) return triples(s);
        Mass mass{};
        auto single = totals.find(s);
        if (single != totals.end()) mass = single->second;
        // Exactly one member of each pair contains the pivot. Equal masks
        // are grouped, preserving first appearance and summation order.
        for (int i : distinct[pivot]) {
            const auto &a = faults[i].bits;
            auto other = totals.find(s ^ a);
            if (other == totals.end()) continue;
            const auto &u = totals.at(a);
            const auto &v = other->second;
            mass[0] += u[0]*v[0] + u[1]*v[1];
            mass[1] += u[0]*v[1] + u[1]*v[0];
        }
        if (!(mass[0] || mass[1])) return triples(s);
        if (std::abs(mass[0]-mass[1]) <= 1e-12 * (mass[0]+mass[1])) return verify;
        return mass[1] > mass[0];
    }

    // Traverse postings in mechanism order, including duplicate masks.
    unsigned char triples(const Mask &s) const {
        int pivot = s.first();
        if (pivot < 0 || !can_cover(s, 3)) return retry;
        double mass[2]{};
        for (int i : by_bit[pivot]) {
            const auto &a = faults[i];
            auto residual = s ^ a.bits;
            int next = residual.first();
            if (next < 0 || !can_cover(residual, 2)) continue;
            for (int j : by_bit[next]) {
                const auto &b = faults[j];
                bool shared = b.bits.has(pivot);
                if (i == j || (shared && j < i)) continue;
                auto it = by_mask.find(residual ^ b.bits);
                if (it == by_mask.end()) continue;
                for (int k : it->second) {
                    if (k == i || k == j || (shared && k < i)) continue;
                    const auto &c = faults[k];
                    mass[a.flip ^ b.flip ^ c.flip] += a.odds * b.odds * c.odds;
                }
            }
        }
        if (!(mass[0] || mass[1])) return retry;
        if (std::abs(mass[0]-mass[1]) <= 1e-12 * (mass[0]+mass[1])) return verify;
        return mass[1] > mass[0];
    }

    unsigned char solve(Mask remaining, const Indices &order, bool partial) const {
        struct Pivot { Mask column; Indices path; };
        std::array<int, width> lookup{};
        std::vector<Pivot> pivots;
        pivots.reserve(std::min<size_t>(order.size(), 96));
        std::vector<Indices> cycles;
        cycles.reserve(32);
        Indices solution;
        for (int index : order) {
            auto column = faults[index].bits;
            Indices path{index};
            int key;
            while ((key = column.last()) >= 0 && lookup[key]) {
                const auto &p = pivots[lookup[key] - 1];
                column = column ^ p.column;
                path = difference(path, p.path);
            }
            if (key >= 0) {
                pivots.push_back({column, std::move(path)});
                lookup[key] = static_cast<int>(pivots.size());
            } else if (cycles.size() < 32) {
                cycles.push_back(std::move(path));
            }
            while ((key = remaining.last()) >= 0 && lookup[key]) {
                const auto &p = pivots[lookup[key] - 1];
                remaining = remaining ^ p.column;
                solution = difference(solution, p.path);
            }
            if (key < 0 && cycles.size() == 32) break;
        }
        if (partial && (remaining.last() >= 0 || cycles.size() < 32)) return retry;
        if (remaining.last() >= 0) return outside;
        double tolerance = 1e-9;
        double scores[33]{};
        bool labels[33]{};
        for (size_t n = 0; n <= cycles.size(); ++n) {
            auto path = n ? difference(solution, cycles[n-1]) : solution;
            double absolute = 0;
            for (int i : path) {
                absolute += std::abs(faults[i].cost);
                scores[n] += faults[i].cost;
                labels[n] ^= faults[i].flip;
            }
            tolerance = std::max(tolerance, 8 * std::numeric_limits<double>::epsilon()
                                * path.size() * absolute);
        }
        auto offset = *std::min_element(scores, scores + cycles.size() + 1);
        double mass[2]{};
        for (size_t n = 0; n <= cycles.size(); ++n)
            mass[labels[n]] += std::exp(offset - scores[n]);
        // Python's compensated sum can differ for nearly equal paths.
        if (std::abs(mass[0]-mass[1]) <= tolerance * (mass[0]+mass[1])) return verify;
        return mass[1] > mass[0];
    }
};

static_assert(sizeof(Mask) == width / 8);
using Bytes = std::pair<const char *, size_t>;
Bytes bytes(PyObject *obj, size_t stride) {
    char *data;
    Py_ssize_t size;
    if (!PyBytes_Check(obj) || PyBytes_AsStringAndSize(obj, &data, &size) < 0 ||
        size % stride) throw std::invalid_argument("invalid packed decoder inputs");
    return {data, static_cast<size_t>(size)/stride};
}

template <class F> PyObject *checked(F fn) {
    try { return fn(); }
    catch (const std::bad_alloc &) { return PyErr_NoMemory(); }
    catch (const std::exception &e) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, e.what());
        return nullptr;
    }
}

PyObject *build(PyObject *, PyObject *obj) {
    return checked([&]() {
        constexpr size_t stride = sizeof(Mask) + 2*sizeof(double) + 1;
        auto [data, count] = bytes(obj, stride);
        if (count > 65536) throw std::invalid_argument("too many mechanisms");
        auto model = std::make_unique<Model>();
        model->faults.reserve(count);
        for (size_t i=0; i<count; ++i, data+=stride) {
            Fault f;
            std::memcpy(&f.bits, data, sizeof(Mask));
            std::memcpy(&f.odds, data+sizeof(Mask), sizeof(double));
            std::memcpy(&f.cost, data+sizeof(Mask)+sizeof(double), sizeof(double));
            f.flip = data[stride-1] != 0;
            if (!std::isfinite(f.cost) || !std::isfinite(f.odds) || f.odds <= 0)
                throw std::invalid_argument("invalid fault weights");
            model->add(f);
        }
        auto result = PyCapsule_New(model.get(), capsule, [](PyObject *obj) {
            delete static_cast<Model *>(PyCapsule_GetPointer(obj, capsule));
        });
        if (result) model.release();
        return result;
    });
}

struct Release {
    PyThreadState *state = PyEval_SaveThread();
    ~Release() { PyEval_RestoreThread(state); }
};

PyObject *decode(PyObject *, PyObject *args) {
    PyObject *handle, *packed, *orders = Py_None;
    int partial = 0;
    if (!PyArg_ParseTuple(args, "OO|Op", &handle, &packed, &orders, &partial)) return nullptr;
    auto model = static_cast<const Model *>(PyCapsule_GetPointer(handle, capsule));
    if (!model) return nullptr;
    return checked([&]() {
        auto [data, count] = bytes(packed, sizeof(Mask));
        std::vector<Indices> rows;
        if (orders != Py_None) {
            if (!PyList_Check(orders) || PyList_Size(orders) != static_cast<Py_ssize_t>(count))
                throw std::invalid_argument("expected one order per record");
            rows.resize(count);
            for (size_t i=0; i<count; ++i) {
                auto row = PyList_GetItem(orders, i);
                if (!PyList_Check(row)) throw std::invalid_argument("expected index list");
                auto length = PyList_Size(row);
                for (Py_ssize_t j=0; j<length; ++j) {
                    auto item = PyList_GetItem(row,j);
                    if (!PyLong_Check(item)) throw std::invalid_argument("expected integer index");
                    long value = PyLong_AsLong(item);
                    if (value < 0 || static_cast<size_t>(value) >= model->faults.size())
                        throw std::invalid_argument("index outside model");
                    rows[i].push_back(static_cast<int>(value));
                }
            }
        }
        std::vector<unsigned char> result(count);
        {
            Release release;
            for (size_t i=0; i<count; ++i) {
                Mask s;
                std::memcpy(&s, data + i*sizeof(Mask), sizeof(Mask));
                result[i] = rows.empty() ? model->triples(s) : model->solve(s, rows[i], partial);
            }
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(result.data()), count);
    });
}

// All cache access happens under the GIL. The released section reads only
// immutable fault data. Codes 5 and 6 indicate hits at batch entry.
PyObject *search(PyObject *, PyObject *args) {
    PyObject *handle, *packed;
    if (!PyArg_ParseTuple(args, "OO", &handle, &packed)) return nullptr;
    auto model = static_cast<const Model *>(PyCapsule_GetPointer(handle, capsule));
    if (!model) return nullptr;
    return checked([&]() {
        auto [data, count] = bytes(packed, sizeof(Mask));
        std::vector<unsigned char> result(count, retry);
        for (size_t i = 0; i < count; ++i) {
            Mask s;
            std::memcpy(&s, data + i*sizeof(Mask), sizeof(Mask));
            auto it = model->cache.entries.find(s);
            if (it != model->cache.entries.end()) result[i] = 5 + it->second->second;
        }
        {
            Release release;
            for (size_t i = 0; i < count; ++i) {
                if (result[i] != retry) continue;
                Mask s;
                std::memcpy(&s, data + i*sizeof(Mask), sizeof(Mask));
                result[i] = model->search(s);
            }
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(result.data()), count);
    });
}

PyObject *commit(PyObject *, PyObject *args) {
    PyObject *handle, *packed, *values;
    Py_ssize_t limit;
    if (!PyArg_ParseTuple(args, "OOOn", &handle, &packed, &values, &limit)) return nullptr;
    auto model = static_cast<Model *>(PyCapsule_GetPointer(handle, capsule));
    if (!model) return nullptr;
    return checked([&]() {
        auto [data, count] = bytes(packed, sizeof(Mask));
        auto [labels, size] = bytes(values, 1);
        if (limit < 1 || size != count ||
            std::any_of(labels, labels + size, [](char v){return v != 0 && v != 1;}))
            throw std::invalid_argument("invalid cache capacity or decisions");
        for (size_t i = 0; i < count; ++i) {
            Mask s;
            std::memcpy(&s, data + i*sizeof(Mask), sizeof(Mask));
            model->cache.put(s, labels[i], limit);
        }
        return PyLong_FromSize_t(model->cache.entries.size());
    });
}

PyMethodDef methods[] = {
    {"search", search, METH_VARARGS, "Check the cache and resolve up to three faults."},
    {"commit", commit, METH_VARARGS, "Commit completed decisions in batch order."},
    {"build", build, METH_O, "Index packed independent detector faults."},
    {"decode", decode, METH_VARARGS, "Resolve a batch of masks or ranked orders."},
    {nullptr, nullptr, 0, nullptr}
};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_sparse_osd", nullptr, -1, methods};
}  // namespace

PyMODINIT_FUNC PyInit__sparse_osd() { return PyModule_Create(&module); }
