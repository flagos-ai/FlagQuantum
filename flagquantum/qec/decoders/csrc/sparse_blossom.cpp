// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <functional>
#include <future>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <numeric>
#include <tuple>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "../../../simulation/stabilizer/csrc/frame_bridge.h"
#include "pair_paths.h"
#include "pymatching/sparse_blossom/matcher/mwpm.h"

namespace {

constexpr char capsule_name[] = "flagquantum.qec.sparse_blossom";
constexpr pm::signed_weight_int max_half_weight = (1 << 24) - 1;
constexpr size_t observable_capacity = sizeof(pm::obs_int) * 8;

struct Edge {
    size_t first;
    size_t second;
    double weight;
    std::vector<size_t> observables;
};

struct Matcher {
    pm::Mwpm solver;
    size_t detectors;
    size_t observables;
    std::mutex mutex;
    std::vector<std::unique_ptr<Matcher>> replicas;
};

// All Python-owned buffers stay alive through the argument tuple or local
// references. Restore the thread state before handling any C++ exception.
struct DetachedThread {
    PyThreadState* state = PyEval_SaveThread();
    ~DetachedThread() { PyEval_RestoreThread(state); }
};

void dispose_matcher(PyObject* capsule) {
    delete static_cast<Matcher*>(PyCapsule_GetPointer(capsule, capsule_name));
}

double weight_scale(const std::vector<Edge>& edges) {
    double maximum = 0;
    bool integral = true;
    for (const auto& edge : edges) {
        maximum = std::max(maximum, edge.weight);
        integral &= std::round(edge.weight) == edge.weight;
    }
    return integral ? 1.0 : max_half_weight / maximum;
}

std::unique_ptr<Matcher> make_matcher(
    size_t detectors, size_t observables, const std::vector<Edge>& edges) {
    // Use PyMatching 2.4's weight discretization. Even weights make collisions
    // occur at integer times.
    double scale = weight_scale(edges);
    const bool wide = observables > observable_capacity;
    pm::SearchGraph search(wide ? detectors : 0);
    const std::vector<size_t> empty;
    pm::MatchingGraph graph(detectors, observables, 2 * scale);
    for (const auto& edge : edges) {
        auto weight = 2 * static_cast<pm::signed_weight_int>(std::round(scale * edge.weight));
        if (edge.second != detectors) {
            graph.add_edge(edge.first, edge.second, weight, wide ? empty : edge.observables);
            if (wide) {
                search.add_edge(edge.first, edge.second, weight, edge.observables);
            }
        }
    }
    // Match the upstream insertion order, including for tied paths.
    for (const auto& edge : edges) {
        if (edge.second == detectors) {
            auto weight = 2 * static_cast<pm::signed_weight_int>(std::round(scale * edge.weight));
            graph.add_boundary_edge(edge.first, weight, wide ? empty : edge.observables);
            if (wide) {
                search.add_boundary_edge(edge.first, weight, edge.observables);
            }
        }
    }
    return std::unique_ptr<Matcher>(new Matcher{
        pm::Mwpm(pm::GraphFlooder(std::move(graph)), pm::SearchFlooder(std::move(search))),
        detectors, observables, {}, {}});
}

bool read_edges(PyObject* records, Py_ssize_t detectors, Py_ssize_t observables, std::vector<Edge>& edges) {
    const auto edge_count = PyTuple_Size(records);
    edges.reserve(edge_count);
    for (Py_ssize_t index = 0; index < edge_count; ++index) {
        Py_ssize_t first;
        Py_ssize_t second;
        double weight;
        PyObject* labels;
        if (!PyArg_ParseTuple(PyTuple_GetItem(records, index), "nndO!",
                              &first, &second, &weight, &PyTuple_Type, &labels)) {
            return false;
        }
        if (first < 0 || first >= second || second > detectors ||
            !std::isfinite(weight) || weight < 0 || weight > max_half_weight) {
            PyErr_SetString(PyExc_ValueError, "Invalid detector edge or weight.");
            return false;
        }
        Edge edge{static_cast<size_t>(first), static_cast<size_t>(second), weight, {}};
        for (Py_ssize_t label = 0; label < PyTuple_Size(labels); ++label) {
            const auto id = PyLong_AsSsize_t(PyTuple_GetItem(labels, label));
            if (PyErr_Occurred()) {
                return false;
            }
            if (id < 0 || id >= observables) {
                PyErr_SetString(PyExc_ValueError, "Logical observable index is outside the graph.");
                return false;
            }
            edge.observables.push_back(static_cast<size_t>(id));
        }
        edges.push_back(std::move(edge));
    }
    return true;
}

PyObject* create(PyObject*, PyObject* arguments) {
    Py_ssize_t detectors;
    Py_ssize_t observables;
    PyObject* records;
    if (!PyArg_ParseTuple(arguments, "nnO!", &detectors, &observables, &PyTuple_Type, &records)) {
        return nullptr;
    }
    if (detectors < 1 || observables < 1 || observables > static_cast<Py_ssize_t>(observable_capacity)) {
        PyErr_SetString(PyExc_ValueError, "Expected at least one detector and 1 to 64 observables.");
        return nullptr;
    }

    try {
        std::vector<Edge> edges;
        if (!read_edges(records, detectors, observables, edges)) {
            return nullptr;
        }
        size_t threads = 1;
        if (const char* value = std::getenv("FQ_SPARSE_BLOSSOM_THREADS")) {
            const char* end = value + std::strlen(value);
            auto result = std::from_chars(value, end, threads);
            if (result.ec != std::errc{} || result.ptr != end || threads < 1 || threads > 32) {
                PyErr_SetString(PyExc_ValueError, "FQ_SPARSE_BLOSSOM_THREADS must be between 1 and 32.");
                return nullptr;
            }
        }
        auto matcher = make_matcher(detectors, observables, edges);
        for (size_t i = 1; i < threads; ++i) {
            matcher->replicas.push_back(make_matcher(detectors, observables, edges));
        }
        PyObject* capsule = PyCapsule_New(matcher.get(), capsule_name, dispose_matcher);
        if (capsule != nullptr) {
            matcher.release();
        }
        return capsule;
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

struct Direct {
    size_t other;
    pm::weight_int weight;
    std::vector<size_t> labels;
};

pm::MatchingResult decode_row(pm::Mwpm& solver, const std::vector<size_t>& events,
                              uint8_t* wide = nullptr,
                              const std::vector<std::vector<Direct>>* direct = nullptr) {
    solver.flooder.queue.cur_time = 0;
    for (size_t detector : events) {
        solver.create_detection_event(&solver.flooder.graph.nodes[detector]);
    }
    for (auto event = solver.flooder.run_until_next_mwpm_notification();
         event.event_type != pm::NO_EVENT; event = solver.flooder.run_until_next_mwpm_notification()) {
        solver.process_event(event);
    }
    if (solver.node_arena.allocated.size() != solver.node_arena.available.size()) {
        solver.reset();
        // Upstream reset explicitly destroys these arenas. Reconstruct them
        // before another decode or the solver's eventual destruction.
        std::construct_at(&solver.node_arena);
        std::construct_at(&solver.flooder.region_arena);
        throw std::invalid_argument("No perfect matching exists for this syndrome.");
    }
    pm::MatchingResult result;
    if (wide) {
        // Recover all label parities along matched paths in a single solve.
        std::vector<pm::CompressedEdge> matches;
        for (size_t detector : events) {
            const auto& node = solver.flooder.graph.nodes[detector];
            if (node.region_that_arrived) {
                solver.shatter_blossom_and_extract_match_edges(node.region_that_arrived_top, matches);
            }
        }
        // Wide windows only request label parity. Once Blossom has chosen
        // the matching, a certified unique one-edge path needs no search.
        if (direct && !direct->empty()) {
            const auto* nodes = solver.flooder.graph.nodes.data();
            std::erase_if(matches, [&](const pm::CompressedEdge& pair) {
                if (!pair.loc_to) return false;
                size_t first = pair.loc_from - nodes, second = pair.loc_to - nodes;
                if (second < first) std::swap(first, second);
                for (const auto& edge : (*direct)[first]) {
                    if (edge.other != second) continue;
                    result.weight += edge.weight;
                    for (auto label : edge.labels) wide[label] ^= 1;
                    return true;
                }
                return false;
            });
        }
        solver.extract_paths_from_match_edges(matches, wide, result.weight);
        return result;
    }
    for (size_t detector : events) {
        const auto& node = solver.flooder.graph.nodes[detector];
        if (node.region_that_arrived) {
            result += solver.shatter_blossom_and_extract_matches(node.region_that_arrived_top);
        }
    }
    return result;
}

PyObject* decode_batch_impl(
    PyObject* arguments, bool packed_shots, bool packed_predictions, bool with_weights) {
    PyObject* capsule;
    PyObject* input;
    if (with_weights) {
        int input_packed;
        int output_packed;
        if (!PyArg_ParseTuple(arguments, "OO!pp", &capsule, &PyBytes_Type, &input,
                              &input_packed, &output_packed)) {
            return nullptr;
        }
        packed_shots = input_packed != 0;
        packed_predictions = output_packed != 0;
    } else if (!PyArg_ParseTuple(arguments, "OO!", &capsule, &PyBytes_Type, &input)) {
        return nullptr;
    }
    auto* matcher = static_cast<Matcher*>(PyCapsule_GetPointer(capsule, capsule_name));
    if (matcher == nullptr) {
        return nullptr;
    }
    char* data;
    Py_ssize_t size;
    if (PyBytes_AsStringAndSize(input, &data, &size) < 0) {
        return nullptr;
    }
    const size_t input_width = packed_shots ? (matcher->detectors + 7) / 8 : matcher->detectors;
    const size_t output_width = packed_predictions ? (matcher->observables + 7) / 8 : matcher->observables;
    if (static_cast<size_t>(size) % input_width != 0) {
        PyErr_SetString(PyExc_ValueError, "Syndrome bytes do not match the graph width.");
        return nullptr;
    }
    const size_t shots = static_cast<size_t>(size) / input_width;
    if (shots > PY_SSIZE_T_MAX / output_width ||
        (with_weights && shots > PY_SSIZE_T_MAX / sizeof(double))) {
        return PyErr_NoMemory();
    }
    PyObject* output = PyBytes_FromStringAndSize(nullptr, shots * output_width);
    if (output == nullptr) {
        return nullptr;
    }
    PyObject* weights = nullptr;
    if (with_weights) {
        weights = PyBytes_FromStringAndSize(nullptr, shots * sizeof(double));
        if (weights == nullptr) {
            Py_DECREF(output);
            return nullptr;
        }
    }
    char* predictions = PyBytes_AsString(output);
    char* weight_data = with_weights ? PyBytes_AsString(weights) : nullptr;
    try {
        {
            DetachedThread detached;
            // A solver mutates its arenas even for a single decode. Acquire
            // and release this lock entirely outside the interpreter lock.
            std::lock_guard<std::mutex> lock(matcher->mutex);
            auto decode = [&](pm::Mwpm& solver, size_t begin, size_t end) {
                std::vector<size_t> events;
                events.reserve(matcher->detectors);
                for (size_t shot = begin; shot < end; ++shot) {
                    char* dest = predictions + shot * output_width;
                    events.clear();
                    const auto* row = reinterpret_cast<const unsigned char*>(data + shot * input_width);
                    const size_t remainder = matcher->detectors % 8;
                    if (packed_shots && remainder && (row[input_width - 1] >> remainder)) {
                        throw std::invalid_argument("Unused packed detector padding bits must be zero.");
                    }
                    if (packed_shots) {
                        // Visit only set bits, in the same detector order as dense input.
                        for (size_t byte = 0; byte < input_width; ++byte) {
                            unsigned bits = row[byte];
                            while (bits) {
                                events.push_back(byte * 8 + std::countr_zero(bits));
                                bits &= bits - 1;
                            }
                        }
                    } else {
                        for (size_t detector = 0; detector < matcher->detectors; ++detector) {
                            if (row[detector]) events.push_back(detector);
                        }
                    }
                    auto result = decode_row(solver, events);
                    auto mask = result.obs_mask;
                    if (with_weights) {
                        // Match upstream's rescaling of the quantized matching cost.
                        double weight = static_cast<double>(result.weight) /
                                        solver.flooder.graph.normalising_constant;
                        std::memcpy(weight_data + shot * sizeof(double), &weight, sizeof(double));
                    }
                    if (packed_predictions) {
                        // Extract bytes explicitly to preserve little-endian bit order on every host.
                        for (size_t byte = 0; byte < output_width; ++byte) {
                            *dest++ = static_cast<char>((mask >> (8 * byte)) & 0xff);
                        }
                    } else {
                        for (size_t observable = 0; observable < matcher->observables; ++observable) {
                            *dest++ = (mask >> observable) & 1;
                        }
                    }
                }
            };
            // Each worker owns a solver and a disjoint range of output rows.
            // Async futures join on destruction, including launch or solve failures.
            const size_t workers = std::min(1 + matcher->replicas.size(), std::max<size_t>(1, shots / 8));
            auto split = [=](size_t i) {
                return (shots / workers) * i + std::min(i, shots % workers);
            };
            std::vector<std::future<void>> tasks;
            for (size_t i = 1; i < workers; ++i) {
                tasks.push_back(std::async(std::launch::async, decode,
                    std::ref(matcher->replicas[i - 1]->solver), split(i), split(i + 1)));
            }
            decode(matcher->solver, 0, split(1));
            for (auto& task : tasks) task.get();
        }
        if (!with_weights) {
            return output;
        }
        PyObject* pair = PyTuple_Pack(2, output, weights);
        Py_DECREF(output);
        Py_DECREF(weights);
        return pair;
    } catch (const std::bad_alloc&) {
        Py_XDECREF(weights);
        Py_DECREF(output);
        return PyErr_NoMemory();
    } catch (const std::exception& error) {
        Py_XDECREF(weights);
        Py_DECREF(output);
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject* decode_batch(PyObject*, PyObject* arguments) {
    return decode_batch_impl(arguments, false, false, false);
}

PyObject* decode_packed_batch(PyObject*, PyObject* arguments) {
    return decode_batch_impl(arguments, true, true, false);
}

PyObject* decode_batch_with_weights(PyObject*, PyObject* arguments) {
    return decode_batch_impl(arguments, false, false, true);
}

constexpr char graph_name[] = "flagquantum.qec.window_graph";
constexpr char stream_name[] = "flagquantum.qec.window_stream";

using Key = std::tuple<size_t, size_t, size_t>;

// Entries belong to one compiled (left, stop, right) window. A hash
// selects a slot, but only equality of the full component syndrome permits reuse.
struct Correction {
    std::array<size_t, 4> events;
    std::array<size_t, 8> flips;
    size_t length = 0;
    size_t count = 0;
};

struct WindowTopology {
    std::vector<size_t> component;
    size_t parts = 0;

    // WindowGraph::mutex covers a complete decision. Reuse scratch across
    // short streams, with the same lifetime and eviction as the matcher.
    std::vector<std::vector<size_t>> groups;
    std::vector<size_t> touched;
    std::vector<std::vector<Direct>> direct;

    // Any alternative to a direct pair uses distinct incident edges at
    // both ends, even when both defects go to the virtual boundary.
    // Compare in the solver's integer units and leave ties to Blossom.
    void index_pairs(size_t n, std::vector<Edge>& edges) {
        const double scale = weight_scale(edges);
        std::vector<double> minimum(n, max_half_weight);
        for (auto& e : edges) {
            e.weight = std::round(scale * e.weight);
            minimum[e.first] = std::min(minimum[e.first], e.weight);
            if (e.second != n) minimum[e.second] = std::min(minimum[e.second], e.weight);
        }
        direct.resize(n);
        for (auto& e : edges) {
            if (e.second != n && e.weight < minimum[e.first] + minimum[e.second]) {
                direct[e.first].push_back({
                    e.second, static_cast<pm::weight_int>(2 * e.weight), std::move(e.observables)});
            }
        }
    }

    // The virtual boundary can absorb any number of defects. Only real
    // detector edges couple decisions. Keep the original matcher so all
    // components retain the same quantization, edge order and label space.
    void partition(size_t n, const std::vector<Edge>& edges) {
        component.resize(n);
        std::iota(component.begin(), component.end(), 0);
        auto root = [&](size_t i) {
            while (component[i] != i) {
                component[i] = component[component[i]];
                i = component[i];
            }
            return i;
        };
        for (const auto& e : edges) {
            if (e.second == n) continue;
            auto a = root(e.first), b = root(e.second);
            component[std::max(a, b)] = std::min(a, b);
        }
        // Parents precede children, so renumber in place.
        for (size_t i = 0; i < n; ++i) {
            component[i] = component[i] == i ? parts++ : component[component[i]];
        }
    }

    std::unique_ptr<Matcher> matcher;
    std::vector<size_t> destinations;
};

struct Window {
    Key key;
    size_t edges = 0;
    std::vector<Correction> corrections;
    std::shared_ptr<WindowTopology> topology;
};

constexpr size_t window_limit = 64;

struct WindowGraph {
    size_t labels, budget, retained = 0;
    std::vector<std::vector<Edge>> rows;
    std::vector<size_t> reach;
    std::list<std::shared_ptr<Window>> windows;
    std::array<Key, 2> terminal{};
    std::mutex mutex;

    WindowGraph(size_t n, size_t m, size_t limit, std::vector<Edge> edges)
        : labels(m), budget(limit), rows(n), reach(n) {
        for (auto& edge : edges) {
            if (edge.second < n) {
                reach[edge.first] = std::max(reach[edge.first], edge.second + 1);
            }
            rows[edge.first].push_back(std::move(edge));
        }
    }

    // Compare the original ordered rows before clipping. Equal relative targets,
    // boundary markers, weights and labels imply identical local solver input,
    // including the order of carry destinations and all tie-breaking decisions.
    bool translates(size_t left, size_t previous, size_t width) const {
        for (size_t i = 0; i < width; ++i) {
            const auto& a = rows[left + i];
            const auto& b = rows[previous + i];
            if (a.size() != b.size()) return false;
            for (size_t j = 0; j < a.size(); ++j) {
                const auto& x = a[j];
                const auto& y = b[j];
                if ((x.second == rows.size()) != (y.second == rows.size()) ||
                    (x.second != rows.size() && x.second - x.first != y.second - y.first) ||
                    x.weight != y.weight || x.observables != y.observables) return false;
            }
        }
        return true;
    }

    void retain(const std::shared_ptr<Window>& w) {
        while (windows.size() >= window_limit || retained > budget - w->edges) {
            auto victim = std::prev(windows.end());
            while (victim != windows.begin() &&
                   ((*victim)->key == terminal[0] || (*victim)->key == terminal[1])) --victim;
            retained -= (*victim)->edges;
            windows.erase(victim);
        }
        windows.push_front(w);
        retained += w->edges;
    }

    std::shared_ptr<Window> get(size_t left, size_t stop, size_t right, size_t& hits,
                                size_t& builds, size_t remaining = SIZE_MAX) {
        Key key(left, stop, right);
        for (auto it = windows.begin(); it != windows.end(); ++it) {
            if ((*it)->key == key) {
                if ((*it)->edges > remaining) return nullptr;
                ++hits;
                windows.splice(windows.begin(), windows, it);
                return windows.front();
            }
        }
        auto w = std::make_shared<Window>();
        w->key = key;
        // Keep the position LRU, edge accounting and syndrome caches independent.
        // Inspect only recent entries to bound lookup work on irregular graphs.
        size_t inspected = 0;
        for (const auto& previous : windows) {
            if (++inspected > 4) break;
            const auto [a, b, c] = previous->key;
            if (b - a != stop - left || c - a != right - left ||
                !translates(left, a, right - left)) continue;
            if (previous->edges > remaining) return nullptr;
            w->edges = previous->edges;
            w->topology = previous->topology;
            retain(w);
            ++builds;  // A new position was admitted to the window cache.
            return w;
        }
        w->topology = std::make_shared<WindowTopology>();
        std::vector<Edge> edges;
        std::map<size_t, size_t> endpoints;
        size_t detectors = 0;
        for (size_t i = left; i < right; ++i) {
            // Clipped edges compete at a virtual boundary. Preserve insertion
            // order even if a later candidate has lower weight.
            std::vector<const Edge*> selected;
            std::map<size_t, size_t> positions;
            for (const auto& e : rows[i]) {
                auto [pos, added] = positions.emplace(std::min(e.second, right), selected.size());
                if (added) {
                    selected.push_back(&e);
                } else if (e.weight < selected[pos->second]->weight) {
                    selected[pos->second] = &e;
                }
            }
            for (auto e : selected) {
                size_t j = std::min(e->second, right);
                detectors = std::max(detectors, (j == right ? i : j) - left + 1);
                Edge local{i - left, j - left, e->weight, {}};
                if (i < stop) {
                    local.observables = e->observables;
                    if (e->second >= stop && e->second < rows.size()) {
                        auto [pos, added] = endpoints.emplace(j, labels + endpoints.size());
                        if (added) {
                            w->topology->destinations.push_back(j - left);
                        }
                        local.observables.push_back(pos->second);
                    }
                }
                if (edges.size() == remaining) return nullptr;
                edges.push_back(std::move(local));
            }
        }
        for (auto& e : edges) {
            if (e.second == right - left) {
                e.second = detectors;
            }
        }
        w->topology->matcher = make_matcher(detectors, labels + endpoints.size(), edges);
        w->edges = edges.size();
        ++builds;
        if (budget && w->edges <= budget) {
            w->topology->partition(detectors, edges);
            w->topology->index_pairs(detectors, edges);
            retain(w);
        }
        return w;
    }
};

using GraphPtr = std::shared_ptr<WindowGraph>;

size_t checked_size(size_t shots, size_t width) {
    if (width && shots > PY_SSIZE_T_MAX / width) {
        throw std::bad_alloc();
    }
    return shots * width;
}

struct Stream {
    GraphPtr graph;
    size_t shots, window, commit, capacity;
    size_t start = 0, columns = 0, peak_columns = 0, peak_rounds = 0, decisions = 0;
    size_t hits = 0, builds = 0;
    std::deque<size_t> widths;
    std::vector<uint8_t> frame, data, prediction;
    std::vector<std::vector<size_t>> active;
    std::vector<size_t> scratch, flips;
    size_t solves = 0, reused = 0, empty = 0;

    Stream(GraphPtr g, size_t n, size_t w, size_t c, size_t cap, bool bounded)
        : graph(std::move(g)), shots(n), window(w), commit(c), capacity(cap),
          frame(checked_size(n, graph->labels)), data(checked_size(n, cap)),
          active(bounded ? 0 : n), fixed(bounded) {}

    // A fixed-capacity caller retains the original byte-bounded storage.
    // Otherwise only fired detector indices survive between advances.
    void fire(size_t shot, size_t detector) {
        if (fixed) {
            data[shot * capacity + columns + detector] = 1;
        } else {
            active[shot].push_back(columns + detector);
        }
    }

    size_t part_solves = 0, part_hits = 0, partial = 0, direct_pairs = 0;
    void correct(Window& w, const std::vector<size_t>& events) {
        if (events.back() >= w.topology->matcher->detectors) {
            throw std::invalid_argument("active isolated detector");
        }
        flips.clear();
        const auto before = part_solves + direct_pairs, hits_before = part_hits;
        // A single shot has no other rows to amortize component lookups.
        // Keep its small syndromes intact for the exact window cache. Two
        // detectors may still take the direct-edge shortcut in compute_part.
        const bool single = shots == 1;
        if (w.topology->parts <= 1 || events.size() == 1 ||
            (events.size() == 2 && (single || w.topology->component[events[0]] == w.topology->component[events[1]]))) {
            match_part(w, events);
        } else {
            auto& groups = w.topology->groups;
            auto& touched = w.topology->touched;
            if (groups.empty()) groups.resize(w.topology->parts);
            try {
                touched.clear();
                for (auto id : events) {
                    auto part = w.topology->component[id];
                    if (groups[part].empty()) touched.push_back(part);
                    groups[part].push_back(id);
                }
                // A pair is the only group eligible for direct correction.
                // Without one, prefer a single flood for a single shot.
                if (single && std::none_of(touched.begin(), touched.end(),
                        [&](size_t part) { return groups[part].size() == 2; })) {
                    match_part(w, events);
                } else {
                    for (auto part : touched) match_part(w, groups[part]);
                }
            } catch (...) {
                for (auto part : touched) groups[part].clear();
                throw;
            }
            for (auto part : touched) groups[part].clear();
        }
        if (before == part_solves + direct_pairs) {
            ++reused;
        } else {
            ++solves;
            if (part_hits != hits_before) ++partial;
        }
    }

    void match_part(Window& w, const std::vector<size_t>& events) {
        const auto first = flips.size();
        Correction* entry = nullptr;
        if (events.size() <= 4 && graph->budget && w.edges <= graph->budget) {
            if (w.corrections.empty()) w.corrections.resize(128);
            size_t hash = events.size();
            for (auto id : events) hash = hash * 31 + id;
            entry = &w.corrections[hash % w.corrections.size()];
            if (entry->length == events.size() &&
                std::equal(events.begin(), events.end(), entry->events.begin())) {
                flips.insert(flips.end(), entry->flips.begin(), entry->flips.begin() + entry->count);
                ++part_hits;
                return;
            }
        }
        compute_part(w, events);
        if (entry && flips.size() - first <= entry->flips.size()) {
            entry->length = events.size();
            entry->count = flips.size() - first;
            std::copy(events.begin(), events.end(), entry->events.begin());
            std::copy(flips.begin() + first, flips.end(), entry->flips.begin());
        }
    }

    void compute_part(Window& w, const std::vector<size_t>& events) {
        auto& m = *w.topology->matcher;
        if (events.size() == 2 && !w.topology->direct.empty()) {
            for (const auto& pair : w.topology->direct[events.front()]) {
                if (pair.other == events.back()) {
                    flips.insert(flips.end(), pair.labels.begin(), pair.labels.end());
                    ++direct_pairs;
                    return;
                }
            }
        }
        ++part_solves;
        if (m.observables > observable_capacity) {
            prediction.assign(m.observables, 0);
            decode_row(m.solver, events, prediction.data(), &w.topology->direct);
            const auto end = prediction.data() + prediction.size();
            auto cur = prediction.data();
            while (auto found = std::memchr(cur, 1, end - cur)) {
                cur = static_cast<uint8_t*>(found);
                flips.push_back(cur++ - prediction.data());
            }
        } else {
            auto mask = decode_row(m.solver, events).obs_mask;
            while (mask) {
                flips.push_back(std::countr_zero(mask));
                mask &= mask - 1;
            }
        }
    }

    void decide(size_t count, size_t offset) {
        if (offset && shots) {
            auto w = graph->get(start, start + offset, start + columns, hits, builds);
            for (size_t shot = 0; shot < shots; ++shot) {
                auto& events = fixed ? scratch : active[shot];
                auto row = fixed ? data.data() + shot * capacity : nullptr;
                if (fixed) {
                    events.clear();
                    for (size_t i = 0; i < columns; ++i) {
                        if (row[i]) events.push_back(i);
                    }
                }
                if (events.empty()) {
                    ++empty;
                    continue;
                }
                correct(*w, events);
                // Rebase the surviving suffix once. Carries are parity
                // toggles: insertion creates a defect, removal cancels it.
                if (!fixed) {
                    size_t kept = 0;
                    for (auto id : events) {
                        if (id >= offset) events[kept++] = id - offset;
                    }
                    events.resize(kept);
                }
                for (auto id : flips) {
                    if (id < graph->labels) {
                        frame[shot * graph->labels + id] ^= 1;
                    } else {
                        auto dest = w->topology->destinations[id - graph->labels];
                        if (fixed) {
                            row[dest] ^= 1;
                        } else {
                            auto target = dest - offset;
                            auto pos = std::lower_bound(events.begin(), events.end(), target);
                            if (pos != events.end() && *pos == target) events.erase(pos);
                            else events.insert(pos, target);
                        }
                    }
                }
                if (fixed) std::memmove(row, row + offset, columns - offset);
            }
            ++decisions;
        }
        start += offset;
        columns -= offset;
        widths.erase(widths.begin(), widths.begin() + count);
    }

    size_t ready(const std::deque<size_t>& pending, size_t left, size_t visible) const {
        auto offset = std::accumulate(pending.begin(), pending.begin() + commit, size_t{0});
        auto first = graph->reach.begin() + left;
        if (std::any_of(first, first + offset, [&](size_t r) { return r > left + visible; })) {
            return SIZE_MAX;
        }
        return offset;
    }

    size_t packet_width(const std::vector<size_t>& rounds) const {
        size_t total = 0;
        for (size_t width : rounds) {
            if (width > graph->rows.size() - start - columns - total) {
                throw std::invalid_argument("too many detectors");
            }
            total += width;
        }
        return total;
    }

    // Plan only from public round sizes. No detector data, shot buffers,
    // corrections or stream positions are touched. For long schedules give
    // the final two decisions priority within the existing edge and slot limits.
    std::pair<size_t, size_t> prewarm(const std::vector<size_t>& rounds) {
        if (start || !widths.empty()) throw std::invalid_argument("stream already started");
        if (packet_width(rounds) != graph->rows.size()) {
            throw std::invalid_argument("incomplete detector schedule");
        }
        if (!shots || !graph->budget) return {0, 0};
        size_t left = 0, visible = 0, remaining = graph->budget;
        size_t found = 0, built = 0;
        std::deque<size_t> pending;
        std::vector<Key> prefix;
        std::array<Key, 2> tail{};
        size_t positions = 0;
        auto record = [&](size_t offset) {
            if (!offset) return;
            Key key(left, left + offset, left + visible);
            if (prefix.size() < window_limit) prefix.push_back(key);
            tail = {tail[1], key};
            ++positions;
        };
        for (auto width : rounds) {
            visible += width;
            pending.push_back(width);
            while (pending.size() >= window) {
                auto offset = ready(pending, left, visible);
                if (offset == SIZE_MAX) break;
                record(offset);
                left += offset;
                visible -= offset;
                pending.erase(pending.begin(), pending.begin() + commit);
            }
        }
        record(visible);
        auto prepare = [&](const Key& key) {
            auto [begin, stop, end] = key;
            auto w = graph->get(begin, stop, end, found, built, remaining);
            if (!w) return false;
            remaining -= w->edges;
            return true;
        };
        graph->terminal = {};
        if (positions > window_limit) {
            for (size_t i = 0; i < tail.size(); ++i) {
                if (prepare(tail[i])) graph->terminal[i] = tail[i];
            }
        }
        for (const auto& key : prefix) {
            if (found + built == window_limit) break;
            if (key == graph->terminal[0] || key == graph->terminal[1]) continue;
            if (!prepare(key)) break;
        }
        return {found, built};
    }

    // Check the complete packet before committing its first round. A fixed
    // buffer must fit the peak overlap, not necessarily the entire packet.
    template <typename ReadRound>
    void ingest(const std::vector<size_t>& rounds, size_t total, ReadRound read_round) {
        if (fixed && total > capacity - columns) {
            auto pending = widths;
            size_t left = start, visible = columns;
            for (size_t width : rounds) {
                visible += width;
                if (visible > capacity) {
                    throw std::length_error("syndrome buffer capacity exceeded");
                }
                pending.push_back(width);
                while (pending.size() >= window) {
                    auto offset = ready(pending, left, visible);
                    if (offset == SIZE_MAX) {
                        break;
                    }
                    left += offset;
                    visible -= offset;
                    pending.erase(pending.begin(), pending.begin() + commit);
                }
            }
        }
        size_t first = 0;
        for (size_t width : rounds) {
            append(width, [&] { read_round(first, width); });
            first += width;
        }
    }

    // Stim is detector-major. Skip zero bytes and ignore padded SIMD lanes.
    size_t detector_row(const uint8_t* row, size_t detector) {
        size_t fired = 0;
        for (size_t base = 0; base < shots; base += 8) {
            unsigned bits = row[base / 8];
            if (shots - base < 8) bits &= (1u << (shots - base)) - 1;
            while (bits) {
                fire(base + std::countr_zero(bits), detector);
                bits &= bits - 1;
                ++fired;
            }
        }
        return fired;
    }

    size_t shot_row(const uint8_t* row, size_t shot, size_t first, size_t width) {
        size_t fired = 0;
        size_t pos = first;
        // Read complete little-endian words without alignment assumptions.
        // Non-byte-aligned rounds and the final partial word use the bit loop.
        if constexpr (std::endian::native == std::endian::little) {
            if (first % 8 == 0) {
                while (first + width - pos >= 64) {
                    uint64_t bits;
                    std::memcpy(&bits, row + pos / 8, sizeof(bits));
                    while (bits) {
                        fire(shot, pos - first + std::countr_zero(bits));
                        bits &= bits - 1;
                        ++fired;
                    }
                    pos += 64;
                }
            }
        }
        while (pos < first + width) {
            auto shift = pos % 8;
            auto take = std::min(8 - shift, first + width - pos);
            unsigned bits = (row[pos / 8] >> shift) & ((1u << take) - 1);
            while (bits) {
                fire(shot, pos - first + std::countr_zero(bits));
                bits &= bits - 1;
                ++fired;
            }
            pos += take;
        }
        return fired;
    }

    static void check_packed(const uint8_t* input, size_t bytes, size_t rows, size_t bits) {
        size_t stride = (bits + 7) / 8;
        if (bytes != checked_size(rows, stride)) {
            throw std::invalid_argument("packed syndrome size mismatch");
        }
        if (bits % 8) {
            for (size_t i = 0; i < rows; ++i) {
                if (input[(i + 1) * stride - 1] >> (bits % 8)) {
                    throw std::invalid_argument("nonzero packed syndrome padding");
                }
            }
        }
    }

    void packet(const uint8_t* input, size_t bytes, const std::vector<size_t>& rounds,
                bool by_detector) {
        size_t total = packet_width(rounds);
        size_t bits = by_detector ? shots : total;
        check_packed(input, bytes, by_detector ? total : shots, bits);
        size_t stride = (bits + 7) / 8;
        ingest(rounds, total, [&](size_t first, size_t width) {
            if (by_detector) {
                for (size_t j = 0; j < width; ++j) detector_row(input + (first + j) * stride, j);
            } else {
                for (size_t shot = 0; shot < shots; ++shot) shot_row(input + shot * stride, shot, first, width);
            }
        });
    }

    // Stim returns either a complete packed prefix or individual detector
    // rows. Read each newly observed bit once, before overlap corrections.
    size_t record(const std::vector<std::pair<const uint8_t*, size_t>>& buffers,
                  const std::vector<size_t>& rounds, bool separate) {
        size_t total = packet_width(rounds);
        size_t first = start + columns;
        size_t count = 0;
        if (separate) {
            if (buffers.size() != total) {
                throw std::invalid_argument("wrong number of detector rows");
            }
            for (const auto& [ptr, length] : buffers) {
                check_packed(ptr, length, 1, shots);
            }
            ingest(rounds, total, [&](size_t pos, size_t width) {
                for (size_t j = 0; j < width; ++j) count += detector_row(buffers[pos + j].first, j);
            });
        } else {
            const auto [ptr, length] = buffers.front();
            if (shots == 1) {
                check_packed(ptr, length, 1, first + total);
                ingest(rounds, total, [&](size_t pos, size_t width) {
                    count += shot_row(ptr, 0, first + pos, width);
                });
            } else {
                auto stride = (shots + 7) / 8;
                if (length != checked_size(first + total, stride)) {
                    throw std::invalid_argument("packed syndrome size mismatch");
                }
                if (stride) {
                    check_packed(ptr + first * stride, total * stride, total, shots);
                }
                ingest(rounds, total, [&](size_t pos, size_t width) {
                    for (size_t j = 0; j < width; ++j) {
                        count += detector_row(ptr + (first + pos + j) * stride, j);
                    }
                });
            }
        }
        return count;
    }

    void push(const uint8_t* input, size_t width, size_t bytes) {
        if (width > graph->rows.size() - start - columns) {
            throw std::invalid_argument("too many detectors");
        }
        if (bytes != checked_size(shots, width) ||
            std::any_of(input, input + bytes, [](uint8_t b) { return b > 1; })) {
            throw std::invalid_argument("expected one binary detector row per shot");
        }
        append(width, [&] {
            for (size_t shot = 0; shot < shots; ++shot) {
                for (size_t j = 0; j < width; ++j) {
                    if (input[shot * width + j]) fire(shot, j);
                }
            }
        });
    }

    void sparse(const uint8_t* input, size_t width, size_t bytes) {
        if (width > graph->rows.size() - start - columns || bytes % (2 * sizeof(int64_t))) {
            throw std::invalid_argument("invalid sparse detector width or coordinates");
        }
        // Validate the complete immutable input before modifying the stream.
        auto pair = [&](size_t i) {
            uint64_t ids[2];
            std::memcpy(ids, input + i, sizeof(ids));
            return std::pair{ids[0], ids[1]};
        };
        std::pair<uint64_t, uint64_t> previous{};
        for (size_t i = 0; i < bytes; i += 16) {
            auto ids = pair(i);
            if (ids.first >= shots || ids.second >= width || (i && ids <= previous)) {
                throw std::invalid_argument("expected sorted unique in-range (shot, detector) pairs");
            }
            previous = ids;
        }
        append(width, [&] {
            for (size_t i = 0; i < bytes; i += 16) {
                auto [shot, detector] = pair(i);
                fire(shot, detector);
            }
        });
    }

    template <typename Fill>
    void append(size_t width, Fill fill) {
        size_t end = columns + width;
        if (fixed && width) {
            if (end > capacity) throw std::length_error("syndrome buffer capacity exceeded");
            for (size_t shot = 0; shot < shots; ++shot) {
                std::memset(data.data() + shot * capacity + columns, 0, width);
            }
        }
        fill();
        columns = end;
        widths.push_back(width);
        peak_columns = std::max(peak_columns, columns);
        peak_rounds = std::max(peak_rounds, widths.size());
        while (widths.size() >= window) {
            auto offset = ready(widths, start, columns);
            if (offset == SIZE_MAX) {
                break;
            }
            decide(commit, offset);
        }
    }

    bool fixed = false;
};

template <typename T, const char* Name>
PyObject* wrap(std::unique_ptr<T> value) {
    auto capsule = PyCapsule_New(value.get(), Name, [](PyObject* obj) {
        delete static_cast<T*>(PyCapsule_GetPointer(obj, Name));
    });
    if (capsule) {
        value.release();
    }
    return capsule;
}

// FQG2 encodes little-endian u32 indices and binary64 probabilities.
// Never reinterpret mapped bytes as host structs (alignment and padding).
constexpr char topology_name[] = "flagquantum.qec.binary_topology";

struct Topology {
    size_t detectors, labels;
    std::vector<Edge> edges;
};

struct GraphReader {
    const unsigned char* ptr;
    size_t left;

    uint32_t word() {
        if (left < 4) throw std::invalid_argument("truncated graph record");
        uint32_t value = uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) |
                         (uint32_t(ptr[2]) << 16) | (uint32_t(ptr[3]) << 24);
        ptr += 4;
        left -= 4;
        return value;
    }

    void read(Topology& graph) {
        if (left > 4 * 1024 * 1024 - 64 || word() != 0x32475146) {
            throw std::invalid_argument("invalid graph header");
        }
        auto count = word();
        if (count > 131072 || count > left / 20) {
            throw std::invalid_argument("invalid edge count");
        }
        graph.edges.reserve(count);
        double previous_probability = 0;
        for (uint32_t i = 0; i < count; ++i) {
            auto a = word(), b = word();
            uint64_t bits = word();
            bits |= uint64_t(word()) << 32;
            double p = std::bit_cast<double>(bits);
            auto n = word();
            if (a >= b || b > graph.detectors || !(p > 0 && p <= 0.5) ||
                n > graph.labels || n > left / 4) {
                throw std::invalid_argument("invalid binary graph edge");
            }
            Edge edge{a, b, std::log((1.0 - p) / p), {}};
            if (!std::isfinite(edge.weight) || edge.weight > max_half_weight) {
                throw std::invalid_argument("invalid edge weight");
            }
            edge.observables.reserve(n);
            for (uint32_t j = 0; j < n; ++j) {
                auto label = word();
                if (label >= graph.labels || (j && label <= edge.observables.back())) {
                    throw std::invalid_argument("invalid edge label");
                }
                edge.observables.push_back(label);
            }
            if (i) {
                const auto& prev = graph.edges.back();
                if (std::tie(edge.first, edge.second, edge.observables, p) <
                    std::tie(prev.first, prev.second, prev.observables, previous_probability)) {
                    throw std::invalid_argument("unsorted graph edges");
                }
            }
            previous_probability = p;
            graph.edges.push_back(std::move(edge));
        }
        if (left) throw std::invalid_argument("trailing graph bytes");
    }
};

PyObject* load_topology(PyObject*, PyObject* args) {
    Py_ssize_t n, m, size;
    PyObject* data;
    char* bytes;
    if (!PyArg_ParseTuple(args, "nnO!", &n, &m, &PyBytes_Type, &data) ||
        PyBytes_AsStringAndSize(data, &bytes, &size) < 0) return nullptr;
    if (n < 1 || m < 0) return PyErr_Format(PyExc_ValueError, "invalid graph dimensions");
    try {
        auto graph = std::make_unique<Topology>();
        graph->detectors = n;
        graph->labels = m;
        {
            DetachedThread detached;
            GraphReader{reinterpret_cast<const unsigned char*>(bytes), static_cast<size_t>(size)}.read(*graph);
        }
        return wrap<Topology, topology_name>(std::move(graph));
    } catch (const std::invalid_argument& error) {
        return PyErr_Format(PyExc_ValueError, "%s", error.what());
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    }
}

PyObject* create_graph(PyObject*, PyObject* args) {
    Py_ssize_t n, m, budget;
    PyObject* records;
    if (!PyArg_ParseTuple(args, "nnOn", &n, &m, &records, &budget)) {
        return nullptr;
    }
    if (n < 0 || m < 0 || budget < 0) {
        return PyErr_Format(PyExc_ValueError, "negative graph size or cache budget");
    }
    try {
        std::vector<Edge> edges;
        if (PyCapsule_IsValid(records, topology_name)) {
            auto* topology = static_cast<Topology*>(PyCapsule_GetPointer(records, topology_name));
            if (topology->detectors != static_cast<size_t>(n) ||
                topology->labels != static_cast<size_t>(m)) {
                return PyErr_Format(PyExc_ValueError, "graph dimensions do not match topology");
            }
            edges = topology->edges;
        } else if (!PyTuple_Check(records)) {
            return PyErr_Format(PyExc_TypeError, "expected edge tuple or topology");
        } else if (!read_edges(records, n, m, edges)) {
            return nullptr;
        }
        return wrap<GraphPtr, graph_name>(std::make_unique<GraphPtr>(
            std::make_shared<WindowGraph>(n, m, budget, std::move(edges))));
    } catch (const std::exception&) {
        return PyErr_NoMemory();
    }
}

PyObject* create_stream(PyObject*, PyObject* args) {
    PyObject* capsule;
    Py_ssize_t n, w, c, cap;
    if (!PyArg_ParseTuple(args, "Onnnn", &capsule, &n, &w, &c, &cap)) {
        return nullptr;
    }
    auto g = static_cast<GraphPtr*>(PyCapsule_GetPointer(capsule, graph_name));
    if (!g) {
        return nullptr;
    }
    if (n < 0 || c < 1 || w <= c || cap < -1) {
        return PyErr_Format(PyExc_ValueError, "invalid stream dimensions");
    }
    try {
        auto stream = std::make_unique<Stream>(*g, n, w, c, cap < 0 ? 0 : cap, cap >= 0);
        return wrap<Stream, stream_name>(std::move(stream));
    } catch (const std::exception&) {
        return PyErr_NoMemory();
    }
}

bool read_widths(PyObject* widths, std::vector<size_t>& rounds) {
    for (Py_ssize_t i = 0; i < PyTuple_Size(widths); ++i) {
        auto n = PyLong_AsSsize_t(PyTuple_GetItem(widths, i));
        if (PyErr_Occurred()) return false;
        if (n < 0) {
            PyErr_SetString(PyExc_ValueError, "negative detector width");
            return false;
        }
        rounds.push_back(n);
    }
    return true;
}

PyObject* prewarm_stream(PyObject*, PyObject* args) {
    PyObject *capsule, *widths;
    if (!PyArg_ParseTuple(args, "OO!", &capsule, &PyTuple_Type, &widths)) return nullptr;
    auto s = static_cast<Stream*>(PyCapsule_GetPointer(capsule, stream_name));
    if (!s) return nullptr;
    try {
        std::vector<size_t> rounds;
        if (!read_widths(widths, rounds)) return nullptr;
        std::pair<size_t, size_t> counts;
        {
            DetachedThread detached;
            std::lock_guard<std::mutex> lock(s->graph->mutex);
            counts = s->prewarm(rounds);
        }
        return Py_BuildValue("(nn)", static_cast<Py_ssize_t>(counts.first),
                             static_cast<Py_ssize_t>(counts.second));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

enum class Input { Dense, Packed, Record, Sparse };

PyObject* advance_impl(PyObject* args, Input mode) {
    const bool packed = mode == Input::Packed || mode == Input::Record;
    int separate = 0;
    Py_ssize_t end = 0;
    PyObject* widths = nullptr;
    int by_detector = 0;
    PyObject* capsule;
    PyObject* input = nullptr;
    Py_ssize_t width = -1, size = 0;
    char* data = nullptr;
    if (mode == Input::Record) {
        if (!PyArg_ParseTuple(args, "OOO!n", &capsule, &input, &PyTuple_Type, &widths, &end)) {
            return nullptr;
        }
        separate = PyTuple_Check(input);
    } else if (packed) {
        if (!PyArg_ParseTuple(args, "OO!O!p", &capsule, &PyBytes_Type, &input,
                              &PyTuple_Type, &widths, &by_detector)) {
            return nullptr;
        }
    } else if (mode == Input::Sparse) {
        if (!PyArg_ParseTuple(args, "OO!n", &capsule, &PyBytes_Type, &input, &width)) return nullptr;
    } else if (!PyArg_ParseTuple(args, "O|O!n", &capsule, &PyBytes_Type, &input, &width)) {
        return nullptr;
    }
    auto s = static_cast<Stream*>(PyCapsule_GetPointer(capsule, stream_name));
    if (!s || (mode != Input::Record && input && PyBytes_AsStringAndSize(input, &data, &size) < 0)) {
        return nullptr;
    }
    try {
        std::vector<size_t> rounds;
        if (packed && !read_widths(widths, rounds)) return nullptr;
        std::vector<std::pair<const uint8_t*, size_t>> buffers;
        size_t fired = 0;
        if (mode == Input::Record) {
            // y# borrows contiguous storage from exporters without a release
            // callback. The argument tuple owns the arrays until we return.
            auto n = separate ? PyTuple_Size(input) : 1;
            buffers.reserve(n);
            for (Py_ssize_t i = 0; i < n; ++i) {
                auto obj = separate ? PyTuple_GetItem(input, i) : input;
                const char* ptr;
                Py_ssize_t length;
                if (!PyArg_Parse(obj, "y#", &ptr, &length)) {
                    return nullptr;
                }
                buffers.emplace_back(reinterpret_cast<const uint8_t*>(ptr), length);
            }
        }
        std::vector<uint8_t> result;
        Py_ssize_t start, decisions, peak_rounds, columns, hits, builds;
        {
            DetachedThread detached;
            std::lock_guard<std::mutex> lock(s->graph->mutex);
            s->hits = s->builds = 0;
            if (mode == Input::Record) {
                if (end < 0 || static_cast<size_t>(end) != s->start + s->columns + s->packet_width(rounds)) {
                    throw std::invalid_argument("detector record is out of sequence");
                }
                fired = s->record(buffers, rounds, separate);
            } else if (packed) {
                s->packet(reinterpret_cast<const uint8_t*>(data), size, rounds, by_detector);
            } else if (mode == Input::Sparse) {
                s->sparse(reinterpret_cast<const uint8_t*>(data), width, size);
            } else if (input) {
                s->push(reinterpret_cast<uint8_t*>(data), width, size);
            } else {
                if (s->start + s->columns != s->graph->rows.size()) {
                    throw std::invalid_argument("incomplete detector stream");
                }
                s->decide(s->widths.size(), s->columns);
                result = s->frame;
            }
            start = s->start;
            decisions = s->decisions;
            peak_rounds = s->peak_rounds;
            columns = s->peak_columns;
            hits = s->hits;
            builds = s->builds;
        }
        if (mode == Input::Record) {
            return Py_BuildValue("(nnnnnnK)", start, decisions, peak_rounds, columns, hits, builds,
                                 static_cast<unsigned long long>(fired));
        }
        return Py_BuildValue("(nnnnnny#)", start, decisions, peak_rounds, columns, hits, builds,
                             result.empty() ? "" : reinterpret_cast<char*>(result.data()),
                             static_cast<Py_ssize_t>(result.size()));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::length_error& e) {
        return PyErr_Format(PyExc_BufferError, "%s", e.what());
    } catch (const std::exception& e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject* advance_stream(PyObject*, PyObject* args) {
    return advance_impl(args, Input::Dense);
}

PyObject* push_packet(PyObject*, PyObject* args) {
    return advance_impl(args, Input::Packed);
}

PyObject* push_record(PyObject*, PyObject* args) {
    return advance_impl(args, Input::Record);
}

// Drive both engines without a Python transition between extraction rounds.
// The caller owns both capsules throughout the detached interval.
PyObject* advance_frame(PyObject*, PyObject* args) {
    PyObject *stream, *frame, *errors;
    Py_ssize_t begin, count;
    if (!PyArg_ParseTuple(args, "OOnnO!", &stream, &frame, &begin, &count, &PyTuple_Type, &errors)) {
        return nullptr;
    }
    auto s = static_cast<Stream*>(PyCapsule_GetPointer(stream, stream_name));
    if (!s) return nullptr;
    auto c = static_cast<fq_frame::Cursor*>(PyCapsule_GetPointer(frame, fq_frame::capsule));
    if (!c) return nullptr;
    if (begin < 0 || count < 1 || static_cast<size_t>(begin) > c->rounds ||
        static_cast<size_t>(count) > c->rounds - begin || c->shots != s->shots ||
        c->detectors != s->graph->rows.size() || c->observables != s->graph->labels) {
        return PyErr_Format(PyExc_ValueError, "incompatible frame dimensions or round range");
    }
    try {
        std::vector<fq_frame::Fault> faults;
        for (Py_ssize_t i = 0; i < PyTuple_Size(errors); ++i) {
            Py_ssize_t round, qubit;
            int axis;
            if (!PyArg_ParseTuple(PyTuple_GetItem(errors, i), "nin", &round, &axis, &qubit)) {
                return nullptr;
            }
            if (round < 0 || round >= count || qubit < 0 || qubit >= (1 << 24) ||
                (axis != 'X' && axis != 'Y' && axis != 'Z') ||
                (!faults.empty() && faults.back().round > static_cast<size_t>(round))) {
                return PyErr_Format(PyExc_ValueError, "invalid ordered frame fault");
            }
            faults.push_back({static_cast<size_t>(round), static_cast<char>(axis), static_cast<uint32_t>(qubit)});
        }
        std::vector<uint8_t> actual;
        bool final = static_cast<size_t>(begin + count) == c->rounds;
        if (final) actual.resize(checked_size(c->shots, c->observables));
        Py_ssize_t start, decisions, peak_rounds, columns, hits, builds;
        size_t fired = 0;
        {
            DetachedThread detached;
            std::lock_guard<std::mutex> lock(s->graph->mutex);
            if (c->busy.test_and_set()) {
                throw std::invalid_argument("frame already in use");
            }
            struct Release {
                fq_frame::Cursor* cursor;
                ~Release() { cursor->busy.clear(); }
            } release{c};
            if (c->position != static_cast<size_t>(begin) || c->consumed != s->start + s->columns) {
                throw std::invalid_argument("frame is out of sequence");
            }
            s->hits = s->builds = 0;
            size_t next = 0;
            fq_frame::Rows rows{};
            for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
                auto first = next;
                while (next < faults.size() && faults[next].round == i) ++next;
                auto error = c->step(c->state, c->position++, next == first ? nullptr : &faults[first],
                                     next - first, rows);
                if (error) throw std::invalid_argument(error);
                if (!rows.count) continue;
                if (rows.count > c->detectors - c->consumed) {
                    throw std::invalid_argument("too many frame detectors");
                }
                s->append(rows.count, [&] {
                    for (size_t j = 0; j < rows.count; ++j) {
                        fired += s->detector_row(rows.detectors + j * rows.detector_stride, j);
                    }
                });
                c->consumed += rows.count;
            }
            if (final) {
                for (size_t j = 0; j < c->observables; ++j) {
                    auto src = rows.observables + j * rows.observable_stride;
                    for (size_t shot = 0; shot < c->shots; ++shot) {
                        actual[shot * c->observables + j] = (src[shot / 8] >> (shot % 8)) & 1;
                    }
                }
            }
            start = s->start;
            decisions = s->decisions;
            peak_rounds = s->peak_rounds;
            columns = s->peak_columns;
            hits = s->hits;
            builds = s->builds;
        }
        return Py_BuildValue("((nnnnnny#)K)", start, decisions, peak_rounds, columns, hits, builds,
                             actual.empty() ? "" : reinterpret_cast<char*>(actual.data()),
                             static_cast<Py_ssize_t>(actual.size()), static_cast<unsigned long long>(fired));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject* push_sparse(PyObject*, PyObject* args) {
    return advance_impl(args, Input::Sparse);
}

PyObject* stream_stats(PyObject*, PyObject* stream) {
    auto s = static_cast<Stream*>(PyCapsule_GetPointer(stream, stream_name));
    if (!s) return nullptr;
    unsigned long long solves, reused, empty;
    {
        DetachedThread detached;
        std::lock_guard<std::mutex> lock(s->graph->mutex);
        solves = s->solves;
        reused = s->reused;
        empty = s->empty;
    }
    return Py_BuildValue("(KKK)", solves, reused, empty);
}

PyObject* component_stats(PyObject*, PyObject* stream) {
    auto s = static_cast<Stream*>(PyCapsule_GetPointer(stream, stream_name));
    if (!s) return nullptr;
    unsigned long long solves, reused, partial, pairs;
    {
        DetachedThread detached;
        std::lock_guard<std::mutex> lock(s->graph->mutex);
        solves = s->part_solves;
        reused = s->part_hits;
        partial = s->partial;
        pairs = s->direct_pairs;
    }
    return Py_BuildValue("(KKKK)", solves, reused, partial, pairs);
}

// Only completed, exclusively owned VM matchers enter the idle pool.
// Retain topology and allocations, never an earlier job's correction keys.
PyObject* clear_corrections(PyObject*, PyObject* capsule) {
    auto g = static_cast<GraphPtr*>(PyCapsule_GetPointer(capsule, graph_name));
    if (!g) return nullptr;
    {
        DetachedThread detached;
        std::lock_guard<std::mutex> lock((*g)->mutex);
        for (auto& w : (*g)->windows) {
            w->corrections.clear();
            w->topology->touched.clear();
        }
    }
    Py_RETURN_NONE;
}

// Edges are directed (source, target, integer weight, frame) uint64 rows.
PyObject* pair_paths(PyObject*, PyObject* args) {
    int size;
    const char* data;
    Py_ssize_t length;
    if (!PyArg_ParseTuple(args, "iy#", &size, &data, &length)) return nullptr;
    using InputArc = std::array<uint64_t, 4>;
    if (size < 1 || size > 2000 || length % sizeof(InputArc)) {
        return PyErr_Format(PyExc_ValueError, "invalid pair table dimensions");
    }
    try {
        std::vector<fq_pairs::Row> rows;
        {
            DetachedThread detached;
            std::vector<std::vector<fq_pairs::Arc>> adj(size);
            for (Py_ssize_t offset = 0; offset < length; offset += sizeof(InputArc)) {
                InputArc edge;
                std::memcpy(edge.data(), data + offset, sizeof(edge));
                const auto [u, v, weight, mask] = edge;
                if (u >= adj.size() || v >= adj.size() || !weight || weight > (1u << 24) - 1) {
                    throw std::invalid_argument("invalid pair table edge");
                }
                adj[u].push_back({uint32_t(v), uint32_t(weight), mask});
            }
            rows = fq_pairs::paths(adj);
        }
        return PyByteArray_FromStringAndSize(
            reinterpret_cast<const char*>(rows.data()), rows.size() * sizeof(fq_pairs::Row));
    } catch (const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch (const std::exception& e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyMethodDef methods[] = {
    {"pair_paths", pair_paths, METH_VARARGS, "Compute packed accelerator paths and ambiguity tags."},
    {"clear_corrections", clear_corrections, METH_O, "Discard syndrome cache entries between VM jobs."},
    {"prewarm_stream", prewarm_stream, METH_VARARGS, "Prepare window positions within the cache budget."},
    {"push_sparse", push_sparse, METH_VARARGS, "Push sorted shot and detector pairs."},
    {"component_stats", component_stats, METH_O, "Return solves, reuses, partially reused windows and direct pairs."},
    {"stream_stats", stream_stats, METH_O, "Return solved, reused and empty shot windows."},
    {"advance_frame", advance_frame, METH_VARARGS, "Simulate and decode an observed range of rounds."},
    {"push_record", push_record, METH_VARARGS, "Read newly observed bits from packed Stim arrays."},
    {"push_packet", push_packet, METH_VARARGS, "Push little-endian packed rounds in sequence."},
    {"load_topology", load_topology, METH_VARARGS, "Validate a binary graph and retain immutable edges."},
    {"create_graph", create_graph, METH_VARARGS, "Compile a streaming detector graph."},
    {"create_stream", create_stream, METH_VARARGS, "Allocate a syndrome stream."},
    {"advance_stream", advance_stream, METH_VARARGS, "Push one round or flush the stream."},
    {"create", create, METH_VARARGS, "Compile a graph for sparse blossom matching."},
    {"decode_batch", decode_batch, METH_VARARGS, "Decode dense rows of detector bits."},
    {"decode_packed_batch", decode_packed_batch, METH_VARARGS, "Decode packed rows of detector bits."},
    {"decode_batch_with_weights", decode_batch_with_weights, METH_VARARGS, "Decode rows and return rescaled matching weights."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_sparse_blossom", nullptr, -1, methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__sparse_blossom() {
    return PyModule_Create(&module);
}
