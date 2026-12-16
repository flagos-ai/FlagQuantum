// Independent OSD-0 rows. Only the read-only topology is shared by workers.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <future>
#include <numeric>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Word = uint64_t;
using Bits = std::vector<Word>;
using Adjacency = std::vector<std::vector<size_t>>;
template <typename T>
using Matrix = py::array_t<T, py::array::c_style | py::array::forcecast>;

void toggle(Bits &bits, size_t i) {
    bits[i / 64] ^= Word{1} << (i % 64);
}

// Return one plus the leading bit, reserving zero for the empty vector.
size_t leading(const Bits &bits, size_t words) {
    while (words && !bits[words - 1]) --words;
    return words ? 64 * words - std::countl_zero(bits[words - 1]) : 0;
}

void add(Bits &dst, const Bits &src, size_t words) {
    for (size_t j = 0; j < words; ++j) dst[j] ^= src[j];
}

struct Pivot {
    Bits mask;
    Bits coordinates;
};

struct Scratch {
    std::vector<Pivot> basis;
    std::vector<size_t> order, columns;
    std::vector<uint8_t> hard;
    Bits residual, correction, mask, coordinates;

    Scratch(size_t d, size_t m)
        : basis(d), order(m), hard(m), residual((d + 63) / 64),
          correction(residual.size()), mask(residual.size()), coordinates(residual.size()) {}
};

class Solver {
    friend class CpuLane;
    const size_t d, nobs;
    const Adjacency checks, labels;
    const bool least_first;

    // The accepted columns are independent, so a residual reduced to zero
    // cannot acquire new nonzero coordinates when the basis is extended.
    bool eliminate(Scratch &s, const double *llr) const {
        size_t remaining = leading(s.residual, s.residual.size());
        if (!remaining) return true;
        for (auto &pivot : s.basis) pivot.mask.clear();
        s.columns.clear();
        std::fill(s.correction.begin(), s.correction.end(), 0);
        std::iota(s.order.begin(), s.order.end(), size_t{0});
        std::sort(s.order.begin(), s.order.end(), [llr, this](size_t i, size_t j) {
            double a = std::abs(llr[i]), b = std::abs(llr[j]);
            return a == b ? i < j : (least_first ? a < b : a > b);
        });
        for (size_t m : s.order) {
            if (checks[m].empty()) continue;
            std::fill(s.mask.begin(), s.mask.end(), 0);
            for (size_t k : checks[m]) toggle(s.mask, k);
            size_t words = 1 + s.columns.size() / 64;
            std::fill_n(s.coordinates.begin(), words, 0);
            toggle(s.coordinates, s.columns.size());
            size_t high = leading(s.mask, s.mask.size());
            while (high) {
                auto &pivot = s.basis[high - 1];
                size_t span = (high + 63) / 64;
                if (pivot.mask.empty()) {
                    pivot.mask.assign(s.mask.begin(), s.mask.begin() + span);
                    pivot.coordinates.assign(s.coordinates.begin(), s.coordinates.begin() + words);
                    s.columns.push_back(m);
                    break;
                }
                add(s.mask, pivot.mask, span);
                add(s.coordinates, pivot.coordinates, pivot.coordinates.size());
                high = leading(s.mask, span);
            }
            while (remaining) {
                const auto &pivot = s.basis[remaining - 1];
                if (pivot.mask.empty()) break;
                add(s.residual, pivot.mask, pivot.mask.size());
                add(s.correction, pivot.coordinates, pivot.coordinates.size());
                remaining = leading(s.residual, pivot.mask.size());
            }
            if (!remaining) {
                for (size_t i = 0; i < s.columns.size(); ++i)
                    s.hard[s.columns[i]] ^= (s.correction[i / 64] >> (i % 64)) & 1;
                return true;
            }
        }
        return false;
    }

    int solve(Scratch &s, const bool *row, const double *llr, bool *out, bool *selected, bool guard = false, size_t *unresolved = nullptr) const {
        std::fill(s.residual.begin(), s.residual.end(), 0);
        for (size_t k = 0; k < d; ++k)
            if (row[k]) toggle(s.residual, k);
        for (size_t m = 0; m < checks.size(); ++m) {
            if (!std::isfinite(llr[m])) return 1;
            s.hard[m] = llr[m] < 0;
            if (s.hard[m])
                for (size_t k : checks[m]) toggle(s.residual, k);
        }
        const bool residual = (guard || unresolved) && leading(s.residual, s.residual.size());
        if (unresolved && residual) ++*unresolved;
        if (!eliminate(s, llr)) return 2;
        if (guard) {
            // Code 4 requests FP64 BP. Reuse the elimination order: ties
            // elsewhere in the graph need not change this correction.
            constexpr double tolerance = 1e-4;
            for (size_t m = 0; m < checks.size(); ++m)
                if (std::abs(llr[m]) <= tolerance) return 4;
            // No residual means eliminate() did not populate order.
            if (residual) {
                for (size_t i = 1; i < s.order.size(); ++i) {
                    auto a = s.order[i - 1], b = s.order[i];
                    if (s.hard[a] == (llr[a] < 0) && s.hard[b] == (llr[b] < 0)) continue;
                    if (std::abs(std::abs(llr[a]) - std::abs(llr[b])) <= tolerance) return 4;
                }
            }
        }
        // Verify Hx = syndrome independently and form the logical projection.
        std::fill_n(out, nobs, false);
        for (size_t m = 0; m < checks.size(); ++m) {
            if (selected) selected[m] = s.hard[m];
            if (!s.hard[m]) continue;
            for (size_t k : checks[m]) toggle(s.residual, k);
            for (size_t k : labels[m]) out[k] = !out[k];
        }
        for (size_t k = 0; k < d; ++k)
            if (((s.residual[k / 64] >> (k % 64)) & 1) != row[k]) return 3;
        return 0;
    }

public:
    Solver(size_t detectors, size_t observables, Adjacency columns, Adjacency logical, bool ascending)
        : d(detectors), nobs(observables), checks(std::move(columns)), labels(std::move(logical)),
          least_first(ascending) {
        if (!d || checks.size() != labels.size()) throw std::invalid_argument("invalid OSD topology");
        for (const auto &column : checks)
            for (size_t k : column)
                if (k >= d) throw std::invalid_argument("invalid detector index");
        for (const auto &column : labels)
            for (size_t k : column)
                if (k >= nobs) throw std::invalid_argument("invalid observable index");
    }

    py::tuple batch(Matrix<bool> rows, Matrix<double> beliefs, size_t workers, bool audit, bool guard) const {
        if (!workers || workers > 64) throw std::invalid_argument("expected 1 to 64 workers");
        if (rows.ndim() != 2 || beliefs.ndim() != 2 || rows.shape(0) != beliefs.shape(0)
            || size_t(rows.shape(1)) != d || size_t(beliefs.shape(1)) != checks.size())
            throw std::invalid_argument("invalid OSD batch shape");
        const size_t count = rows.shape(0), m = checks.size();
        if (nobs > size_t(PY_SSIZE_T_MAX) / std::max<size_t>(count, 1))
            throw std::invalid_argument("OSD output shape exceeds addressable memory");
        py::array_t<bool> predictions({count, nobs}), chosen({count, audit ? m : size_t{0}});
        py::array_t<int> status(count);
        const auto *input = rows.data();
        const auto *post = beliefs.data();
        auto *output = predictions.mutable_data();
        auto *mechanisms = chosen.mutable_data();
        auto *codes = status.mutable_data();
        {
            py::gil_scoped_release release;
            std::atomic<size_t> next{0};
            auto run = [&]() {
                Scratch scratch(d, m);
                for (;;) {
                    size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    codes[i] = solve(scratch, input + i*d, post + i*m, output + i*nobs,
                                     audit ? mechanisms + i*m : nullptr, guard);
                    if (codes[i]) {
                        std::fill_n(output + i*nobs, nobs, false);
                        if (audit) std::fill_n(mechanisms + i*m, m, false);
                    }
                }
            };
            std::vector<std::future<void>> jobs;
            for (size_t i = 1; i < std::min(count, workers); ++i)
                jobs.emplace_back(std::async(std::launch::async, run));
            if (count) run();
            for (auto &job : jobs) job.get();
        }
        return py::make_tuple(predictions, status, chosen);
    }
};
// A single reusable FP64 BP lane. All mutable buffers are protected by the
// lane mutex, including the OSD basis. The caller owns the result array.
class CpuLane {
    Solver solver;
    Scratch scratch;
    std::mutex mutex;
    std::vector<size_t> offsets, vars;
    std::vector<double> priors, totals, tangent, incoming;
    std::vector<uint8_t> parity;
    size_t iterations;
    static constexpr double limit = 1.0 - 1e-12;

    bool settled(const bool *row) {
        std::fill(parity.begin(), parity.end(), 0);
        for (size_t m = 0; m < totals.size(); ++m)
            if (totals[m] < 0)
                for (auto k : solver.checks[m]) parity[k] ^= 1;
        return std::equal(parity.begin(), parity.end(), row);
    }

    void decode(const bool *row, bool *out, size_t &unresolved) {
        totals = priors;
        std::fill(tangent.begin(), tangent.end(), 0.0);
        for (size_t step = 0; step < iterations && !settled(row); ++step) {
            totals = priors;
            for (size_t k = 0; k < solver.d; ++k) {
                const size_t end = offsets[k + 1];
                double prefix = row[k] ? -1.0 : 1.0;
                for (size_t i = offsets[k]; i < end; ++i) {
                    // Preserve reference product order even near saturation.
                    double product = prefix;
                    for (size_t j = i + 1; j < end; ++j) product *= tangent[j];
                    prefix *= tangent[i];
                    incoming[i] = 2 * std::atanh(std::clamp(product, -limit, limit));
                    totals[vars[i]] += incoming[i];
                }
            }
            if (step + 1 < iterations)
                for (size_t i = 0; i < vars.size(); ++i) {
                    const double x = totals[vars[i]] - incoming[i];
                    tangent[i] = std::clamp(std::tanh(std::clamp(x, -64., 64.) * .5), -limit, limit);
                }
        }
        // solve verifies the syndrome and skips elimination for zero residual.
        if (solver.solve(scratch, row, totals.data(), out, nullptr, false, &unresolved))
            throw std::invalid_argument("no verified BP+OSD correction for syndrome");
    }

public:
    CpuLane(size_t d, size_t nobs, Adjacency columns, Adjacency labels, bool ascending,
            std::vector<double> prior, size_t steps)
        : solver(d, nobs, std::move(columns), std::move(labels), ascending),
          scratch(d, solver.checks.size()), offsets(d + 1), priors(std::move(prior)),
          totals(priors.size()), parity(d), iterations(steps) {
        if (priors.size() != solver.checks.size() || !steps || !nobs)
            throw std::invalid_argument("invalid BP dimensions or iterations");
        for (double value : priors)
            if (!std::isfinite(value)) throw std::invalid_argument("invalid BP prior");
        for (const auto &col : solver.checks)
            for (auto k : col) ++offsets[k + 1];
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto next = offsets;
        vars.resize(offsets.back());
        for (size_t m = 0; m < solver.checks.size(); ++m)
            for (auto k : solver.checks[m]) vars[next[k]++] = m;
        tangent.resize(vars.size());
        incoming.resize(vars.size());
        scratch.columns.reserve(std::min(d, priors.size()));
    }

    size_t run(py::array_t<bool, py::array::c_style> rows,
             py::array_t<bool, py::array::c_style> output) {
        if (rows.ndim() != 2 || output.ndim() != 2 || rows.shape(0) != output.shape(0)
            || size_t(rows.shape(1)) != solver.d || size_t(output.shape(1)) != solver.nobs)
            throw std::invalid_argument("invalid CPU lane shape");
        const bool *src = rows.data();
        bool *dst = output.mutable_data();
        const size_t count = rows.shape(0);
        if (count && reinterpret_cast<uintptr_t>(src) < reinterpret_cast<uintptr_t>(dst + output.size())
            && reinterpret_cast<uintptr_t>(dst) < reinterpret_cast<uintptr_t>(src + rows.size()))
            throw std::invalid_argument("input and output must not overlap");
        py::gil_scoped_release release;
        std::lock_guard<std::mutex> lock(mutex);
        size_t unresolved = 0;
        for (size_t i = 0; i < count; ++i)
            decode(src + i * solver.d, dst + i * solver.nobs, unresolved);
        return unresolved;
    }
};
}  // namespace

PYBIND11_MODULE(_native_osd, module) {
    py::class_<CpuLane>(module, "CpuLane")
        .def(py::init<size_t, size_t, Adjacency, Adjacency, bool, std::vector<double>, size_t>())
        .def("run", &CpuLane::run, py::arg("rows").noconvert(), py::arg("output").noconvert());
    py::class_<Solver>(module, "Solver")
        .def(py::init<size_t, size_t, Adjacency, Adjacency, bool>(),
             py::arg("detectors"), py::arg("observables"), py::arg("columns"),
             py::arg("logical"), py::arg("least_first") = false)
        .def("batch", &Solver::batch, py::arg("rows"), py::arg("beliefs"),
             py::arg("workers"), py::arg("audit") = false, py::arg("guard") = false);
}
