// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"

namespace py = pybind11;
namespace {
using Clock = std::chrono::steady_clock;
using Ns = std::chrono::nanoseconds;
template <class T> using Array = py::array_t<T, py::array::c_style>;

struct Lane {
    pm::UserGraph graph;
    std::vector<uint64_t> events;
    explicit Lane(const stim::DetectorErrorModel &dem)
        : graph(pm::detector_error_model_to_user_graph(dem, true, pm::NUM_DISTINCT_WEIGHTS)) {
        graph.get_mwpm_with_search_graph();
        events.reserve(dem.count_detectors());
    }
    void decode(const uint8_t *row, size_t width, uint8_t *out, size_t outputs) {
        events.clear();
        for (size_t j = 0; j < width; ++j)
            if (row[j]) events.push_back(j);
        std::fill_n(out, outputs, 0);
        pm::total_weight_int weight = 0;
        pm::decode_detection_events(graph.get_mwpm_with_search_graph(), events, out, weight, true);
    }
};

struct Slot {
    Clock::time_point arrival;
    Clock::time_point started;
    Clock::time_point admitted, claimed, finished, published;
    size_t sequence, occupancy, target;
    bool woke;
    bool done = false;
};

// Used only by replay_diagnostics. Time the stream lock, excluding the
// internal condition_variable_any lock. One predicate wait can relock often.
struct TimedLock {
    std::unique_lock<std::mutex> &guard;
    int64_t elapsed = 0;
    void unlock() { guard.unlock(); }
    void lock() {
        auto start = Clock::now();
        guard.lock();
        elapsed += std::chrono::duration_cast<Ns>(Clock::now() - start).count();
    }
};

struct RunQueue {
    std::ifstream counters;
    int64_t read() {
        int64_t cpu, delay;
        if (!counters.is_open()) return -1;
        counters.clear();
        counters.seekg(0);
        return counters >> cpu >> delay ? delay : -1;
    }
};

class Stream {
    size_t width, outputs, limit;
    Ns deadline, cost{35000};
    std::vector<Slot> slots;
    std::vector<uint8_t> rows, answers;
    std::vector<std::unique_ptr<Lane>> lanes;
    std::vector<std::thread> threads;
    std::mutex mu, owner;
    std::condition_variable work, ready;
    std::condition_variable_any diagnostic_ready;
    bool diagnosing = false;
    size_t accepted = 0, assigned = 0, delivered = 0;
    size_t active = 0, peak = 0;
    const bool broadcast, adaptive;
    bool tracing = false, delivery_trace = false;
    bool stopping = false;
    std::exception_ptr error;

    void check() const {
        if (error) std::rethrow_exception(error);
    }
    size_t target() const {
        if (!adaptive) return lanes.size();
        size_t pending = accepted - delivered;
        return pending >= 8 ? 4 : pending >= 2 ? 2 : 1;
    }
    void signal() {
        if (broadcast) work.notify_all();
        else work.notify_one();
    }
    void worker(Lane &lane) noexcept {
        try {
            std::unique_lock lock(mu);
            while (true) {
                // Count productive returns from a blocking wait once per batch.
                auto runnable = [&] {
                    return stopping || (assigned < accepted && active < target());
                };
                bool slept = !runnable();
                if (slept) work.wait(lock, runnable);
                if (error || assigned == accepted) return;
                size_t start = assigned, n = std::min(limit, accepted - assigned);
                auto t = Clock::now();
                auto slack = deadline - (t - slots[start % slots.size()].arrival);
                if (slack >= cost) n = std::min(n, static_cast<size_t>(slack / cost));
                assigned += n;
                if (assigned < accepted && active + 1 < target()) signal();
                peak = std::max(peak, ++active);
                const bool record = tracing;
                const size_t selected = target();
                lock.unlock();
                for (size_t j = 0; j < n; ++j) {
                    size_t k = (start + j) % slots.size();
                    if (record) {
                        slots[k].claimed = t;
                        slots[k].woke = slept && j == 0;
                        slots[k].target = selected;
                    }
                    slots[k].started = Clock::now();
                    lane.decode(rows.data() + k * width, width, answers.data() + k * outputs, outputs);
                    if (record) slots[k].finished = Clock::now();
                }
                auto elapsed = std::chrono::duration_cast<Ns>(Clock::now() - t);
                lock.lock();
                --active;
                cost = std::max(Ns(1), (cost * 7 + elapsed / static_cast<int64_t>(n)) / 8);
                for (size_t j = 0; j < n; ++j) slots[(start + j) % slots.size()].done = true;
                if (delivery_trace) {
                    // All rows in this batch become visible together under mu.
                    const auto published = Clock::now();
                    for (size_t j = 0; j < n; ++j)
                        slots[(start + j) % slots.size()].published = published;
                }
                if (diagnosing) diagnostic_ready.notify_one();
                else ready.notify_one();
            }
        } catch (...) {
            std::lock_guard lock(mu);
            if (!error) error = std::current_exception();
            stopping = true;
            work.notify_all();
            ready.notify_all();
            diagnostic_ready.notify_all();
        }
    }
    void stop() {
        {
            std::lock_guard lock(mu);
            stopping = true;
            work.notify_all();
        }
        for (auto &thread : threads) if (thread.joinable()) thread.join();
    }
    void put(const uint8_t *x, Clock::time_point arrival) {
        size_t k = accepted++ % slots.size();
        std::memcpy(rows.data() + k * width, x, width);
        slots[k].arrival = arrival;
        slots[k].done = false;
    }
    bool available() const { return delivered < accepted && slots[delivered % slots.size()].done; }
    void take(uint8_t *out) {
        size_t k = delivered++ % slots.size();
        std::memcpy(out, answers.data() + k * outputs, outputs);
    }
    std::unique_lock<std::mutex> acquire() {
        std::unique_lock lock(owner, std::try_to_lock);
        if (!lock) throw std::runtime_error("concurrent producer or reader");
        return lock;
    }
    static void validate(const Array<bool> &a, size_t columns) {
        if (a.ndim() != 2 || static_cast<size_t>(a.shape(1)) != columns)
            throw std::invalid_argument("invalid bit matrix width");
    }

public:
    Stream(const std::string &text, int workers, int capacity, int batch, int64_t budget, bool wake_all, bool dynamic)
        : limit(batch), deadline(budget), broadcast(wake_all), adaptive(dynamic) {
        if (adaptive && workers != 4)
            throw std::invalid_argument("adaptive replay requires four workers");
        if (workers < 1 || workers > 128 || batch < 1 || capacity < batch || budget < 1)
            throw std::invalid_argument("invalid stream settings");
        stim::DetectorErrorModel dem(text);
        width = dem.count_detectors();
        outputs = dem.count_observables();
        if (!width || !outputs || std::max(width, outputs) > SIZE_MAX / capacity)
            throw std::invalid_argument("invalid DEM dimensions");
        slots.resize(capacity);
        rows.resize(capacity * width);
        answers.resize(capacity * outputs);
        for (int i = 0; i < workers; ++i) lanes.emplace_back(std::make_unique<Lane>(dem));
        try {
            for (auto &lane : lanes) threads.emplace_back(&Stream::worker, this, std::ref(*lane));
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Stream() { stop(); }
    void close() {
        auto guard = acquire();
        stop();
        check();
    }
    size_t submit(const Array<bool> &input) {
        validate(input, width);
        const auto *x = reinterpret_cast<const uint8_t *>(input.data());
        size_t count = input.shape(0);
        py::gil_scoped_release release;
        auto guard = acquire();
        std::lock_guard lock(mu);
        check();
        if (stopping) throw std::runtime_error("closed stream");
        size_t n = std::min(count, slots.size() - (accepted - delivered));
        auto now = Clock::now();
        for (size_t i = 0; i < n; ++i) put(x + i * width, now);
        if (n) signal();
        return n;
    }
    size_t read(Array<bool> &output, bool wait) {
        validate(output, outputs);
        auto *y = reinterpret_cast<uint8_t *>(output.mutable_data());
        size_t count = output.shape(0);
        py::gil_scoped_release release;
        auto guard = acquire();
        std::unique_lock lock(mu);
        if (wait && count && delivered < accepted)
            ready.wait(lock, [&] { return error || available(); });
        check();
        size_t n = 0;
        while (n < count && available()) take(y + outputs * n++);
        return n;
    }

    // Native open-loop driver. Input rows cycle, arrival offsets never slide.
    template<bool Trace, bool Delivery = false, bool Admission = false, bool Diagnostics = false> py::tuple replay(const Array<bool> &input, const Array<int64_t> &offsets) {
        validate(input, width);
        if (!input.shape(0) || offsets.ndim() != 1 || !offsets.size())
            throw std::invalid_argument("empty replay or invalid schedule");
        size_t count = offsets.size(), period = input.shape(0);
        auto *due = offsets.data();
        if (due[0] < 0 || !std::is_sorted(due, due + count) || due[count-1] > 86400000000000LL)
            throw std::invalid_argument("expected ordered offsets within one day");
        Array<bool> predictions({count, outputs});
        Array<int64_t> latency(count), waiting(count);
        constexpr size_t columns = Diagnostics ? 16 : Admission ? 14 : Delivery ? 9 : 7;
        Array<int64_t> stages({Trace ? count : size_t(0), columns});
        auto *trace = stages.mutable_data();
        const auto *x = reinterpret_cast<const uint8_t *>(input.data());
        auto *y = reinterpret_cast<uint8_t *>(predictions.mutable_data());
        auto *lag = latency.mutable_data(), *queue = waiting.mutable_data();
        size_t concurrency, pending = 0;
        {
            py::gil_scoped_release release;
            auto guard = acquire();
            std::unique_lock lock(mu);
            check();
            if (stopping || delivered != accepted) throw std::runtime_error("need idle open stream");
            std::unique_ptr<RunQueue> scheduler;
            if constexpr (Diagnostics) {
                scheduler = std::make_unique<RunQueue>();
#ifdef __linux__
                scheduler->counters.open("/proc/thread-self/schedstat");
#endif
            }
            diagnosing = Diagnostics;
            tracing = Trace;
            delivery_trace = Delivery;
            peak = 0;
            size_t pos = 0, out = 0;
            TimedLock timed{lock};
            int64_t delay = -1;
            auto origin = Clock::now();
            auto wait_begin = origin;
            int64_t wait_kind = 0;
            auto offset = [&](Clock::time_point point) {
                return std::chrono::duration_cast<Ns>(point - origin).count();
            };
            while (out < count) {
                // A condition-variable return already includes mutex reacquisition.
                auto resumed = origin;
                if constexpr (Admission) resumed = Clock::now();
                check();
                while (available()) {
                    auto &slot = slots[delivered % slots.size()];
                    take(y + out * outputs);
                    lag[out] = std::chrono::duration_cast<Ns>(Clock::now() - slot.arrival).count();
                    queue[out] = std::chrono::duration_cast<Ns>(slot.started - slot.arrival).count();
                    if constexpr (Trace) {
                        auto *row = trace + columns * out;
                        row[0] = slot.sequence;
                        row[1] = std::chrono::duration_cast<Ns>(slot.admitted - origin).count();
                        row[2] = std::chrono::duration_cast<Ns>(slot.claimed - origin).count();
                        row[3] = std::chrono::duration_cast<Ns>(slot.finished - origin).count();
                        row[4] = slot.occupancy;
                        row[5] = slot.woke;
                        row[6] = slot.target;
                        if constexpr (Delivery) {
                            row[7] = std::chrono::duration_cast<Ns>(slot.published - origin).count();
                            // Head is ready once published and its predecessor has left.
                            row[8] = out ? std::max(row[7], due[out-1] + lag[out-1]) : row[7];
                        }
                    }
                    ++out;
                }
                if (out == count) break;
                auto now = Clock::now();
                size_t before = pos;
                while (pos < count && pos - out < slots.size() && origin + Ns(due[pos]) <= now) {
                    auto enqueue = origin;
                    if constexpr (Admission) enqueue = Clock::now();
                    put(x + (pos % period) * width, origin + Ns(due[pos]));
                    if constexpr (Trace) {
                        auto &slot = slots[(accepted - 1) % slots.size()];
                        slot.sequence = pos;
                        slot.admitted = Clock::now();
                        slot.occupancy = pos + 1 - out;
                        if constexpr (Admission) {
                            auto *row = trace + columns * pos;
                            row[9] = offset(wait_begin);
                            row[10] = offset(resumed);
                            row[11] = offset(now);
                            row[12] = offset(enqueue);
                            row[13] = wait_kind;
                            if constexpr (Diagnostics) {
                                row[14] = timed.elapsed;
                                row[15] = delay;
                            }
                        }
                    }
                    ++pos;
                }
                pending = std::max(pending, pos - out);
                if (pos > before) signal();
                auto done = [&] { return error || available(); };
                const bool full_or_finished = pos == count || pos - out == slots.size();
                if constexpr (Admission) {
                    wait_kind = full_or_finished ? 2 : 1;
                    wait_begin = Clock::now();
                }
                if constexpr (Diagnostics) {
                    timed.elapsed = 0;
                    auto prior = scheduler->read();
                    if (full_or_finished) diagnostic_ready.wait(timed, done);
                    else diagnostic_ready.wait_until(timed, origin + Ns(due[pos]), done);
                    auto after = scheduler->read();
                    delay = prior >= 0 && after >= prior ? after - prior : -1;
                } else if (full_or_finished) ready.wait(lock, done);
                else ready.wait_until(lock, origin + Ns(due[pos]), done);
            }
            diagnosing = false;
            tracing = false;
            delivery_trace = false;
            concurrency = peak;
        }
        if constexpr (Trace)
            return py::make_tuple(predictions, latency, waiting, concurrency, pending, stages);
        return py::make_tuple(predictions, latency, waiting, concurrency, pending);
    }
};
}

PYBIND11_MODULE(_native_matching, m) {
    py::class_<Stream>(m, "Stream")
        .def(py::init<const std::string &, int, int, int, int64_t, bool, bool>(), py::arg("dem"),
             py::arg("workers") = 2, py::arg("capacity") = 64, py::arg("batch") = 16,
             py::arg("deadline_ns") = 1000000, py::arg("wake_all") = false,
             py::arg("adaptive") = false, py::call_guard<py::gil_scoped_release>())
        .def("submit", &Stream::submit, py::arg("rows").noconvert())
        .def("read_into", &Stream::read, py::arg("out").noconvert(), py::arg("wait") = true)
        .def("replay", &Stream::replay<false>, py::arg("rows").noconvert(), py::arg("offsets").noconvert())
        .def("replay_trace", &Stream::replay<true>, py::arg("rows").noconvert(), py::arg("offsets").noconvert())
        .def("replay_delivery", &Stream::replay<true, true>, py::arg("rows").noconvert(),
             py::arg("offsets").noconvert())
        .def("replay_admission", &Stream::replay<true, true, true>, py::arg("rows").noconvert(),
             py::arg("offsets").noconvert())
        .def("replay_diagnostics", &Stream::replay<true, true, true, true>,
             py::arg("rows").noconvert(), py::arg("offsets").noconvert())
        .def("close", &Stream::close, py::call_guard<py::gil_scoped_release>());
}
