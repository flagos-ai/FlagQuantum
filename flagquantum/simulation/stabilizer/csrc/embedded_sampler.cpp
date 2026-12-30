// FlagQuantum's private CPython bridge to the pinned Stim measurement sampler.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include "frame_bridge.h"
#include "frame_output.h"
#include "sparse_frames.h"
#include "affine_records.h"
#include "gpu_events.h"
#include <charconv>
#include <cstdlib>
#include <cstdio>
#include <vector>

#include <algorithm>
#include <cstring>
#include <cerrno>
#include <system_error>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include "stim/circuit/circuit.h"
#include "stim/stabilizers/pauli_string.h"
#include "stim/io/measure_record_writer.h"
#include "stim/io/measure_record_reader.h"
#include "stim/mem/simd_bit_table.h"
#include "stim/simulators/frame_simulator_util.h"
#include "stim/simulators/error_analyzer.h"
#include "stim/simulators/dem_sampler.h"
#include "stim/simulators/measurements_to_detection_events.h"
#include "stim/simulators/tableau_simulator.h"
#include "stim/util_bot/probability_util.h"

namespace {

constexpr char capsule_name[] = "flagquantum.embedded_stim_sampler";
constexpr size_t width = stim::MAX_BITWORD_WIDTH;
static_assert(width <= 1024, "the reviewed shot-data estimate assumes SIMD width <= 1024");

size_t checked_add(size_t left, size_t right) {
    if (right > std::numeric_limits<size_t>::max() - left) {
        throw std::invalid_argument("Shot data size overflow.");
    }
    return left + right;
}

size_t checked_mul(size_t left, size_t right) {
    if (left && right > std::numeric_limits<size_t>::max() / left) {
        throw std::invalid_argument("Shot data size overflow.");
    }
    return left * right;
}

size_t rounded_simd(size_t value) {
    return checked_mul(checked_add(value, 1023) / 1024, 1024);
}

size_t shot_principal_bytes(size_t shots, size_t columns, bool packed) {
    const size_t stride = packed ? checked_add(columns, 7) / 8 : columns;
    const size_t scratch = checked_mul(
        checked_mul(rounded_simd(columns), rounded_simd(std::max<size_t>(shots, 64))), 2) / 8;
    const size_t transposed = checked_mul(rounded_simd(columns), 2) / 8;
    return checked_add(checked_add(checked_mul(shots, stride), scratch),
                       checked_add(transposed, 65536));
}

size_t shot_output_bound(size_t shots, size_t columns, stim::SampleFormat format) {
    if (format == stim::SampleFormat::SAMPLE_FORMAT_B8) {
        return checked_mul(shots, checked_add(columns, 7) / 8);
    }
    if (format == stim::SampleFormat::SAMPLE_FORMAT_PTB64) {
        if (shots % 64) throw std::invalid_argument("ptb64 shots must be a multiple of 64.");
        return checked_mul(checked_mul(shots / 64, columns), 8);
    }
    if (format == stim::SampleFormat::SAMPLE_FORMAT_01 ||
        format == stim::SampleFormat::SAMPLE_FORMAT_R8) {
        return checked_mul(shots, checked_add(columns, 1));
    }
    const size_t digits = std::to_string(columns - 1).size();
    if (format == stim::SampleFormat::SAMPLE_FORMAT_HITS) {
        return checked_mul(shots, std::max<size_t>(1, checked_mul(columns, digits + 1)));
    }
    return checked_mul(shots, checked_add(5, checked_mul(columns, digits + 2)));
}

size_t sampling_threads() {
    const char *value = std::getenv("FQ_STABILIZER_THREADS");
    if (!value) return 1;
    const char *end = value + std::strlen(value);
    size_t threads = 0;
    auto result = std::from_chars(value, end, threads);
    if (result.ec != std::errc{} || result.ptr != end || threads < 1 || threads > 32)
        throw std::invalid_argument("FQ_STABILIZER_THREADS must be between 1 and 32.");
    return threads;
}

struct CompiledFrames {
    stim::Circuit circuit;
    stim::CircuitStats stats;
    stim::simd_bits<width> reference;
    std::optional<fq_frame::DetectorPlan> direct;
    bool sparse_eligible;

    CompiledFrames(stim::Circuit source, bool use_dem)
        : circuit(std::move(source)),
          stats(circuit.compute_stats()), reference(0),
          sparse_eligible(!use_dem && fq_frame::sparse_eligible(circuit)) {
        if (use_dem) {
            direct.emplace(circuit, stats);
        } else {
            reference = stim::TableauSimulator<width>::reference_sample_circuit(circuit);
        }
    }
};

struct Sampler {
    std::shared_ptr<const CompiledFrames> plan;
    const stim::Circuit &circuit;
    const stim::simd_bits<width> &reference;
    const size_t threads = sampling_threads();
    const std::vector<int> cpus = fq_frame::worker_cpus();
    bool sparse = false;
    bool adaptive_sparse = false;
    bool consider_dem = false;
    size_t remaining = 8192;
    std::optional<fq_frame::DetectorPlan> selected;

    const fq_frame::DetectorPlan *detector_plan(size_t shots) {
        if (plan->direct) return &*plan->direct;
        if (consider_dem) {
            remaining -= std::min(remaining, shots);
            if (!remaining) {
                consider_dem = false;
                try {
                    fq_frame::DetectorPlan candidate(circuit, plan->stats);
                    double toggles = 0;
                    for (const auto &[p, g] : candidate.groups) toggles += p * g.targets.size();
                    if (toggles <= 0.1 * (candidate.detectors + candidate.observables))
                        selected.emplace(std::move(candidate));
                } catch (const std::invalid_argument &) {
                    // Non-representable disjoint noise still has an exact frame path.
                }
            }
        }
        return selected ? &*selected : nullptr;
    }

    std::mt19937_64 rng;

    Sampler(std::shared_ptr<const CompiledFrames> source, std::mt19937_64 generator)
        : plan(std::move(source)), circuit(plan->circuit), reference(plan->reference),
          rng(std::move(generator)) {
        if (const char *mode = std::getenv("FQ_STABILIZER_SPARSE")) {
            adaptive_sparse = !std::strcmp(mode, "auto");
            if (!adaptive_sparse && std::strcmp(mode, "1") && std::strcmp(mode, "0"))
                throw std::invalid_argument("FQ_STABILIZER_SPARSE must be 0, 1 or auto.");
            sparse = plan->sparse_eligible && (*mode == '1' ||
                (adaptive_sparse && fq_frame::low_density(circuit, plan->stats.num_qubits)));
        }
        if (const char *mode = std::getenv("FQ_STABILIZER_DETECTORS")) {
            consider_dem = !std::strcmp(mode, "auto") && plan->stats.num_detectors > 0;
        }
    }
};

void destroy_sampler(PyObject *capsule) {
    delete static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
}

PyObject *start_stream(std::shared_ptr<const CompiledFrames> plan, PyObject *seed) {
    try {
        auto rng = seed == Py_None ? stim::externally_seeded_rng() : std::mt19937_64{};
        if (seed != Py_None) {
            const auto value = PyLong_AsUnsignedLongLong(seed);
            if (PyErr_Occurred()) {
                return nullptr;
            }
            rng.seed(value ^ stim::INTENTIONAL_VERSION_SEED_INCOMPATIBILITY);
        }
        auto sampler = std::make_unique<Sampler>(std::move(plan), std::move(rng));
        PyObject *capsule = PyCapsule_New(sampler.get(), capsule_name, destroy_sampler);
        if (capsule != nullptr) {
            sampler.release();
        }
        return capsule;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject *make_sampler(stim::Circuit circuit, PyObject *seed, bool direct = false) {
    return start_stream(std::make_shared<CompiledFrames>(std::move(circuit), direct), seed);
}

PyObject *new_stream(PyObject *, PyObject *args) {
    PyObject *capsule, *seed;
    if (!PyArg_ParseTuple(args, "OO", &capsule, &seed)) return nullptr;
    auto *source = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!source) return nullptr;
    return start_stream(source->plan, seed);
}

PyObject *prepare(PyObject *, PyObject *args) {
    const char *text;
    PyObject *seed;
    if (!PyArg_ParseTuple(args, "sO", &text, &seed)) {
        return nullptr;
    }
    try {
        return make_sampler(stim::Circuit(text), seed);
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

// The Python lowering already encodes gates, arguments and record lookbacks.
// Retain Stim's validation and fusion without a text round trip.
stim::GateTarget operation_target(PyObject *target) {
    PyObject *axis = nullptr;
    if (PyTuple_Check(target)) {
        if (PyTuple_Size(target) != 2) throw std::invalid_argument("Invalid Pauli target.");
        axis = PyTuple_GetItem(target, 1);
        target = PyTuple_GetItem(target, 0);
    }
    const auto q = PyLong_AsLong(target);
    if (PyErr_Occurred() || q <= -(1L << 24) || q >= (1L << 24))
        throw std::invalid_argument("Invalid operation target.");
    if (axis == nullptr)
        return q < 0 ? stim::GateTarget::rec(int32_t(q)) : stim::GateTarget::qubit(uint32_t(q));
    if (q < 0 || !PyUnicode_Check(axis)) throw std::invalid_argument("Invalid Pauli target.");
    if (!PyUnicode_CompareWithASCIIString(axis, "X")) return stim::GateTarget::x(q);
    if (!PyUnicode_CompareWithASCIIString(axis, "Y")) return stim::GateTarget::y(q);
    if (!PyUnicode_CompareWithASCIIString(axis, "Z")) return stim::GateTarget::z(q);
    throw std::invalid_argument("Invalid Pauli axis.");
}

PyObject *prepare_operations(PyObject *, PyObject *args) {
    PyObject *ops, *seed;
    if (!PyArg_ParseTuple(args, "OO", &ops, &seed)) return nullptr;
    try {
        if (!PyTuple_Check(ops)) throw std::invalid_argument("Expected operation tuple.");
        stim::Circuit circuit;
        std::vector<stim::GateTarget> targets;
        std::vector<double> values;
        size_t original_width = 0;
        const auto n = PyTuple_Size(ops);
        for (Py_ssize_t i = 0; i < n; ++i) {
            auto *op = PyTuple_GetItem(ops, i);
            if (!PyTuple_Check(op) || PyTuple_Size(op) != 3)
                throw std::invalid_argument("Invalid operation.");
            Py_ssize_t length;
            auto *name = PyUnicode_AsUTF8AndSize(PyTuple_GetItem(op, 0), &length);
            if (!name) return nullptr;
            const auto &gate = stim::GATE_DATA.at(std::string_view(name, size_t(length)));
            auto *wires = PyTuple_GetItem(op, 1);
            if (!PyTuple_Check(wires)) throw std::invalid_argument("Expected target tuple.");
            targets.clear();
            for (Py_ssize_t k = 0; k < PyTuple_Size(wires); ++k)
                targets.push_back(operation_target(PyTuple_GetItem(wires, k)));
            auto *params = PyTuple_GetItem(op, 2);
            values.clear();
            if (PyTuple_Check(params)) {
                for (Py_ssize_t k = 0; k < PyTuple_Size(params); ++k) {
                    values.push_back(PyFloat_AsDouble(PyTuple_GetItem(params, k)));
                    if (PyErr_Occurred()) return nullptr;
                }
            } else if (params != Py_None) {
                values.push_back(PyFloat_AsDouble(params));
                if (PyErr_Occurred()) return nullptr;
            }
            stim::CircuitInstruction candidate(gate.id, values, targets, {});
            // Cancel only validated, adjacent inverse Cliffords on identical
            // ordered qubits. Never combine across measurements or feedback.
            if ((gate.flags & stim::GATE_IS_UNITARY) && values.empty() &&
                targets.size() == (gate.flags & stim::GATE_TARGETS_PAIRS ? 2 : 1) &&
                !circuit.operations.empty() &&
                circuit.operations.back().gate_type == gate.best_candidate_inverse_id &&
                circuit.operations.back().targets == candidate.targets &&
                std::all_of(targets.begin(), targets.end(), [](const auto &t) { return t.is_qubit_target(); })) {
                candidate.validate();
                for (const auto &t : targets)
                    original_width = std::max(original_width, size_t(t.qubit_value()) + 1);
                circuit.operations.pop_back();
                continue;
            }
            circuit.safe_append(candidate);
        }
        // Preserve qubit allocation and seeded frame initialization.
        if (original_width && original_width > circuit.count_qubits())
            circuit.safe_append_u("I", {uint32_t(original_width - 1)});
        return make_sampler(std::move(circuit), seed);
    } catch (const std::exception &error) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject *sample(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t shots;
    int packed;
    if (!PyArg_ParseTuple(args, "Onp", &capsule, &shots, &packed)) {
        return nullptr;
    }
    auto *sampler = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (sampler == nullptr) {
        return nullptr;
    }
    try {
        if (sampler->plan->direct) throw std::invalid_argument("Detector plan has no measurement reference.");
        const size_t columns = sampler->plan->stats.num_measurements;
        const size_t stride = packed ? (columns + 7) / 8 : columns;
        if (shots <= 0 || stride == 0 ||
            size_t(shots) > size_t(std::numeric_limits<Py_ssize_t>::max()) / stride) {
            throw std::invalid_argument("Invalid embedded sampler output dimensions.");
        }
        PyObject *buffer = PyByteArray_FromStringAndSize(nullptr, Py_ssize_t(size_t(shots) * stride));
        if (!buffer) return nullptr;
        auto *output = reinterpret_cast<uint8_t *>(PyByteArray_AsString(buffer));
        try {
            fq_frame::batches(size_t(shots), sampler->threads, sampler->cpus, sampler->rng,
                [&](size_t start, size_t count, std::mt19937_64 &rng) {
                    if (sampler->sparse && (!sampler->adaptive_sparse || shots >= 1024)) {
                        // Bound the worst case even when errors spread through fanout.
                        const size_t tile = std::max<size_t>(1, (1u << 18) /
                            std::max<size_t>(1, sampler->plan->stats.num_qubits));
                        for (size_t i = 0; i < count; i += tile)
                            fq_frame::sparse_measure(sampler->circuit, sampler->reference,
                                std::min(tile, count-i), stride, packed, output + (start+i)*stride, rng);
                        return;
                    }
                    auto rows = stim::sample_batch_measurements(
                        sampler->circuit, sampler->reference, count, rng, true);
                    fq_frame::write_rows(rows, output + start * stride, count, columns, packed);
                });
        } catch (...) {
            Py_DECREF(buffer);
            throw;
        }
        return buffer;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

stim::SampleFormat parse_format(const char *format) {
    if (strcmp(format, "01") == 0) return stim::SampleFormat::SAMPLE_FORMAT_01;
    if (strcmp(format, "b8") == 0) return stim::SampleFormat::SAMPLE_FORMAT_B8;
    if (strcmp(format, "r8") == 0) return stim::SampleFormat::SAMPLE_FORMAT_R8;
    if (strcmp(format, "hits") == 0) return stim::SampleFormat::SAMPLE_FORMAT_HITS;
    if (strcmp(format, "dets") == 0) return stim::SampleFormat::SAMPLE_FORMAT_DETS;
    if (strcmp(format, "ptb64") == 0) return stim::SampleFormat::SAMPLE_FORMAT_PTB64;
    throw std::invalid_argument("Unknown sample file format.");
}

PyObject *write_shot_records(PyObject *, PyObject *args) {
    PyObject *data;
    Py_ssize_t shots_arg, nm_arg, nd_arg, no_arg;
    const char *path, *format;
    int packed;
    if (!PyArg_ParseTuple(args, "Onpssnnn", &data, &shots_arg, &packed, &path,
                          &format, &nm_arg, &nd_arg, &no_arg)) {
        return nullptr;
    }
    try {
        if (!PyByteArray_Check(data)) {
            throw std::invalid_argument("Shot data must be an owned bytearray.");
        }
        if (shots_arg < 0 || nm_arg < 0 || nd_arg < 0 || no_arg < 0 ||
            nm_arg > PY_SSIZE_T_MAX - nd_arg ||
            nm_arg + nd_arg > PY_SSIZE_T_MAX - no_arg) {
            throw std::invalid_argument("Invalid shot data dimensions.");
        }
        const size_t shots = size_t(shots_arg);
        const size_t nm = size_t(nm_arg), nd = size_t(nd_arg), no = size_t(no_arg);
        if ((nm == 0 && nd + no == 0) || (nm != 0 && (nd != 0 || no != 0))) {
            throw std::invalid_argument("Invalid measurement, detector and observable sections.");
        }
        const size_t columns = nm + nd + no;
        const auto output_format = parse_format(format);
        const size_t stride = packed ? (columns + 7) / 8 : columns;
        const size_t expected = checked_mul(shots, stride);
        if (expected > size_t(PY_SSIZE_T_MAX) ||
            PyByteArray_Size(data) != Py_ssize_t(expected)) {
            throw std::invalid_argument("Shot data byte length disagrees with its dimensions.");
        }
        if (shot_principal_bytes(shots, columns, packed != 0) > 64 * 1024 * 1024) {
            throw std::invalid_argument("Shot data principal payload exceeds the 64 MiB limit.");
        }
        if (shot_output_bound(shots, columns, output_format) > 1024ULL * 1024 * 1024) {
            throw std::invalid_argument("Shot data output exceeds the 1 GiB limit.");
        }
        const auto *input = reinterpret_cast<const uint8_t *>(PyByteArray_AsString(data));
        if (input == nullptr) return nullptr;
        if (packed && columns % 8) {
            const uint8_t mask = uint8_t(255 ^ ((1u << (columns % 8)) - 1));
            for (size_t shot = 0; shot < shots; ++shot) {
                if (input[shot * stride + stride - 1] & mask) {
                    throw std::invalid_argument("Shot data has nonzero packed padding bits.");
                }
            }
        } else if (!packed) {
            for (size_t index = 0; index < expected; ++index) {
                if (input[index] > 1) {
                    throw std::invalid_argument("Dense shot data contains a nonbinary value.");
                }
            }
        }

        errno = 0;
        FILE *raw_file = fopen(path, "wb");
        if (raw_file == nullptr) {
            throw std::system_error(errno ? errno : EIO, std::generic_category(),
                                    "Could not open staged shot-data output");
        }
        std::unique_ptr<FILE, decltype(&fclose)> file(raw_file, fclose);
        stim::simd_bits<width> reference(0);
        for (size_t offset = 0; offset < shots; offset += 64) {
            const size_t block_shots = std::min<size_t>(64, shots - offset);
            stim::simd_bit_table<width> table(columns, block_shots);
            for (size_t column = 0; column < columns; ++column) {
                for (size_t shot = 0; shot < block_shots; ++shot) {
                    const size_t source_row = offset + shot;
                    const bool value = packed
                        ? ((input[source_row * stride + column / 8] >> (column % 8)) & 1) != 0
                        : input[source_row * stride + column] != 0;
                    table[column][shot] = value;
                }
            }
            const char first = nm == 0 ? 'D' : 'M';
            const char second = nm == 0 ? 'L' : 'M';
            stim::write_table_data(raw_file, block_shots, columns, reference, table,
                                   output_format, first, second, nm + nd);
            if (ferror(raw_file)) {
                throw std::system_error(errno ? errno : EIO, std::generic_category(),
                                        "Failed writing staged shot data");
            }
        }
        if (fflush(raw_file) != 0 || ferror(raw_file)) {
            throw std::system_error(errno ? errno : EIO, std::generic_category(),
                                    "Failed flushing staged shot data");
        }
        FILE *closed = file.release();
        if (fclose(closed) != 0) {
            throw std::system_error(errno ? errno : EIO, std::generic_category(),
                                    "Failed closing staged shot data");
        }
        Py_RETURN_NONE;
    } catch (const std::system_error &error) {
        PyErr_SetString(PyExc_OSError, error.what());
        return nullptr;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject *write_measurements(PyObject *args, bool select_format) {
    PyObject *capsule;
    Py_ssize_t shots;
    const char *path;
    const char *format = "b8";
    const bool parsed = select_format
        ? PyArg_ParseTuple(args, "Onss", &capsule, &shots, &path, &format)
        : PyArg_ParseTuple(args, "Ons", &capsule, &shots, &path);
    if (!parsed) {
        return nullptr;
    }
    auto *sampler = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (sampler == nullptr) {
        return nullptr;
    }
    try {
        if (sampler->plan->direct) throw std::invalid_argument("Detector plan has no measurement reference.");
        if (shots <= 0) {
            throw std::invalid_argument("Invalid embedded sampler shot count.");
        }
        const auto output_format = parse_format(format);
        if (output_format == stim::SampleFormat::SAMPLE_FORMAT_PTB64 && shots % 64) {
            throw std::invalid_argument("ptb64 shots must be a multiple of 64.");
        }
        std::unique_ptr<FILE, decltype(&fclose)> file(fopen(path, "wb"), fclose);
        if (file == nullptr) {
            throw std::runtime_error("Could not open the staged measurement output.");
        }
        stim::sample_batch_measurements_writing_results_to_disk(
            sampler->circuit, sampler->reference, size_t(shots), file.get(),
            output_format, sampler->rng);
        const bool write_failed = ferror(file.get()) != 0;
        if (fclose(file.release()) != 0 || write_failed) {
            throw std::runtime_error("Could not complete the staged measurement output.");
        }
        Py_RETURN_NONE;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}


PyObject *write_b8(PyObject *, PyObject *args) {
    return write_measurements(args, false);
}

PyObject *write_records(PyObject *, PyObject *args) {
    return write_measurements(args, true);
}


constexpr char converter_capsule_name[] = "flagquantum.embedded_stim_converter";

struct Converter {
    stim::Circuit circuit;
    stim::CircuitStats stats;
    stim::simd_bits<width> reference;

    explicit Converter(const char *text)
        : circuit(text), stats(circuit.compute_stats()), reference(0) {
        // Preserve the SDK's rejection of nondeterministic declared parities.
        stim::ErrorAnalyzer::circuit_to_detector_error_model(
            circuit, false, false, false, 0, false, false);
        reference = stim::TableauSimulator<width>::reference_sample_circuit(circuit);
    }
};

void destroy_converter(PyObject *capsule) {
    delete static_cast<Converter *>(PyCapsule_GetPointer(capsule, converter_capsule_name));
}

PyObject *prepare_converter(PyObject *, PyObject *args) {
    const char *text;
    if (!PyArg_ParseTuple(args, "s", &text)) {
        return nullptr;
    }
    try {
        auto converter = std::make_unique<Converter>(text);
        PyObject *capsule = PyCapsule_New(
            converter.get(), converter_capsule_name, destroy_converter);
        if (capsule != nullptr) {
            converter.release();
        }
        return capsule;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject *convert_records(PyObject *, PyObject *args) {
    PyObject *capsule;
    const char *raw;
    Py_ssize_t length, shots;
    if (!PyArg_ParseTuple(args, "Oy#n", &capsule, &raw, &length, &shots)) {
        return nullptr;
    }
    auto *converter = static_cast<Converter *>(
        PyCapsule_GetPointer(capsule, converter_capsule_name));
    if (converter == nullptr) {
        return nullptr;
    }
    try {
        const auto &stats = converter->stats;
        const size_t measurements = stats.num_measurements;
        const size_t detectors = stats.num_detectors;
        const size_t observables = stats.num_observables;
        const size_t limit = size_t(std::numeric_limits<Py_ssize_t>::max());
        if (shots <= 0 || measurements == 0 || detectors == 0 ||
            size_t(shots) > limit / measurements ||
            size_t(length) != size_t(shots) * measurements ||
            size_t(shots) > limit / detectors ||
            (observables != 0 && size_t(shots) > limit / observables)) {
            throw std::invalid_argument("Invalid embedded conversion dimensions.");
        }
        stim::simd_bit_table<width> records(measurements, size_t(shots));
        stim::simd_bit_table<width> sweeps(0, size_t(shots));
        stim::simd_bit_table<width> results(detectors + observables, size_t(shots));
        for (size_t shot = 0; shot < size_t(shots); ++shot) {
            for (size_t column = 0; column < measurements; ++column) {
                const unsigned char bit = raw[shot * measurements + column];
                if (bit > 1) {
                    throw std::invalid_argument("Measurement bytes must be binary.");
                }
                records[column][shot] = bit;
            }
        }
        stim::measurements_to_detection_events_helper(
            records, sweeps, results, converter->circuit.aliased_noiseless_circuit(),
            stats, converter->reference, true);
        PyObject *pair = PyTuple_New(2);
        if (pair == nullptr) {
            return nullptr;
        }
        for (size_t part = 0; part < 2; ++part) {
            const size_t columns = part == 0 ? detectors : observables;
            const size_t offset = part == 0 ? 0 : detectors;
            PyObject *buffer = PyByteArray_FromStringAndSize(
                nullptr, Py_ssize_t(size_t(shots) * columns));
            if (buffer == nullptr) {
                Py_DECREF(pair);
                return nullptr;
            }
            auto *output = PyByteArray_AsString(buffer);
            for (size_t shot = 0; shot < size_t(shots); ++shot) {
                for (size_t column = 0; column < columns; ++column) {
                    output[shot * columns + column] = bool(results[offset + column][shot]);
                }
            }
            PyTuple_SetItem(pair, Py_ssize_t(part), buffer);
        }
        return pair;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}


PyObject *convert_file(PyObject *, PyObject *args) {
    PyObject *capsule;
    const char *input_path, *input_format, *output_path, *output_format, *obs_path, *obs_format;
    int append;
    if (!PyArg_ParseTuple(args, "Osssspzs", &capsule, &input_path, &input_format,
                          &output_path, &output_format, &append, &obs_path, &obs_format)) {
        return nullptr;
    }
    auto *converter = static_cast<Converter *>(PyCapsule_GetPointer(capsule, converter_capsule_name));
    if (converter == nullptr) return nullptr;
    try {
        const auto in_format = parse_format(input_format);
        const auto out_format = parse_format(output_format);
        const auto logical_format = parse_format(obs_format);
        const auto &stats = converter->stats;
        if (out_format == stim::SampleFormat::SAMPLE_FORMAT_PTB64 ||
            (obs_path && logical_format == stim::SampleFormat::SAMPLE_FORMAT_PTB64) ||
            stats.num_measurements == 0 || stats.num_measurements > 65536 ||
            stats.num_qubits > 4096 || stats.num_detectors + stats.num_observables > 65536) {
            throw std::invalid_argument("Invalid embedded file conversion request.");
        }
        auto padded = [](size_t n) { return std::max(size_t(1024), ((n + 1023) / 1024) * 1024); };
        const size_t rows = padded(stats.num_measurements) +
            2 * padded(stats.num_detectors + stats.num_observables) + 2 * padded(stats.num_qubits) +
            2 * padded(2 * stats.num_measurements) + padded(stats.num_observables) + 4 * padded(0) + 8;
        if (rows * 128 > 64 * 1024 * 1024) {
            throw std::invalid_argument("Embedded conversion principal tables exceed 64 MiB.");
        }
        std::unique_ptr<FILE, decltype(&fclose)> input(fopen(input_path, "rb"), fclose);
        if (!input) throw std::runtime_error("Could not open the measurement snapshot.");
        std::unique_ptr<FILE, decltype(&fclose)> output(fopen(output_path, "wb"), fclose);
        std::unique_ptr<FILE, decltype(&fclose)> obs(obs_path ? fopen(obs_path, "wb") : nullptr, fclose);
        if (!output || (obs_path && !obs)) throw std::runtime_error("Could not open staged conversion output.");
        stim::stream_measurements_to_detection_events_helper<width>(
            input.get(), in_format, nullptr, stim::SampleFormat::SAMPLE_FORMAT_01,
            output.get(), out_format, converter->circuit.aliased_noiseless_circuit(),
            stats, append, converter->reference, obs.get(), logical_format);
        bool failed = ferror(input.get()) != 0 || ferror(output.get()) != 0;
        if (obs) {
            failed |= ferror(obs.get()) != 0;
            failed |= fclose(obs.release()) != 0;
        }
        failed |= fclose(input.release()) != 0;
        failed |= fclose(output.release()) != 0;
        if (failed) throw std::runtime_error("Could not complete staged conversion files.");
        Py_RETURN_NONE;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}


PyObject *prepare_detector(PyObject *self, PyObject *args) {
    const char *text;
    PyObject *seed;
    int direct = 0;
    if (!PyArg_ParseTuple(args, "sO|p", &text, &seed, &direct)) {
        return nullptr;
    }
    try {
        stim::Circuit circuit(text);
        // Gauge rejection concerns the ideal circuit, not exact noisy DEM admission.
        stim::ErrorAnalyzer::circuit_to_detector_error_model(
            circuit.aliased_noiseless_circuit(), false, false, false, 0, false, false);
        return make_sampler(std::move(circuit), seed, direct);
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject *sample_detectors(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t shots;
    if (!PyArg_ParseTuple(args, "On", &capsule, &shots)) {
        return nullptr;
    }
    auto *sampler = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (sampler == nullptr) {
        return nullptr;
    }
    try {
        const auto &stats = sampler->plan->stats;
        const size_t limit = size_t(std::numeric_limits<Py_ssize_t>::max());
        if (shots <= 0 || (stats.num_detectors && size_t(shots) > limit / stats.num_detectors) ||
            (stats.num_observables && size_t(shots) > limit / stats.num_observables)) {
            throw std::invalid_argument("Invalid embedded detector sample dimensions.");
        }
        const auto *direct = sampler->detector_plan(size_t(shots));
        PyObject *pair = PyTuple_New(2);
        if (!pair) return nullptr;
        uint8_t *output[2];
        for (size_t part = 0; part < 2; ++part) {
            const size_t columns = part ? stats.num_observables : stats.num_detectors;
            auto *buffer = PyByteArray_FromStringAndSize(nullptr, Py_ssize_t(size_t(shots) * columns));
            if (!buffer) {
                Py_DECREF(pair);
                return nullptr;
            }
            output[part] = reinterpret_cast<uint8_t *>(PyByteArray_AsString(buffer));
            PyTuple_SetItem(pair, Py_ssize_t(part), buffer);
        }
        try {
            fq_frame::batches(size_t(shots), sampler->threads, sampler->cpus, sampler->rng,
                [&](size_t start, size_t count, std::mt19937_64 &rng) {
                    if (direct) {
                        direct->sample(count, rng, output[0] + start * stats.num_detectors,
                                                      output[1] + start * stats.num_observables);
                        return;
                    }
                    auto records = stim::sample_batch_detection_events<width>(sampler->circuit, count, rng);
                    fq_frame::write_events(records.first, output[0] + start * stats.num_detectors,
                                           count, stats.num_detectors);
                    fq_frame::write_events(records.second, output[1] + start * stats.num_observables,
                                           count, stats.num_observables);
                });
        } catch (...) {
            Py_DECREF(pair);
            throw;
        }
        return pair;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject *write_detectors(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t shots;
    const char *path, *format, *obs_path, *obs_format;
    int prepend, append;
    if (!PyArg_ParseTuple(args, "Onssppzs", &capsule, &shots, &path, &format,
                          &prepend, &append, &obs_path, &obs_format)) return nullptr;
    auto *sampler = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (sampler == nullptr) return nullptr;
    try {
        auto output_format = parse_format(format);
        auto observable_format = parse_format(obs_format);
        if (shots <= 0 || prepend + append + (obs_path != nullptr) > 1 ||
            ((output_format == stim::SampleFormat::SAMPLE_FORMAT_PTB64 ||
              (obs_path && observable_format == stim::SampleFormat::SAMPLE_FORMAT_PTB64)) && shots % 64)) {
            throw std::invalid_argument("Invalid embedded detector file request.");
        }
        std::unique_ptr<FILE, decltype(&fclose)> file(fopen(path, "wb"), fclose);
        std::unique_ptr<FILE, decltype(&fclose)> obs(obs_path ? fopen(obs_path, "wb") : nullptr, fclose);
        if (!file || (obs_path && !obs)) throw std::runtime_error("Could not open staged detector output.");
        stim::sample_batch_detection_events_writing_results_to_disk<width>(
            sampler->circuit, size_t(shots), prepend, append, file.get(),
            output_format, sampler->rng, obs.get(), observable_format);
        bool failed = ferror(file.get()) != 0;
        if (obs) {
            failed |= ferror(obs.get()) != 0;
            failed |= fclose(obs.release()) != 0;
        }
        failed |= fclose(file.release()) != 0;
        if (failed) throw std::runtime_error("Could not complete staged detector output.");
        Py_RETURN_NONE;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject *detector_error_model(PyObject *, PyObject *args) {
    const char *text;
    if (!PyArg_ParseTuple(args, "s", &text)) {
        return nullptr;
    }
    try {
        stim::Circuit circuit(text);
        auto model = stim::ErrorAnalyzer::circuit_to_detector_error_model(
            circuit, false, false, false, 0, false, false);
        const auto result = model.str();
        if (result.size() > 16 * 1024 * 1024) {
            throw std::invalid_argument("Embedded DEM text exceeds 16 MiB.");
        }
        return PyUnicode_FromStringAndSize(result.data(), Py_ssize_t(result.size()));
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

constexpr uint64_t experiment_limit = 1'000'000;

struct TextExperiment {
    stim::Circuit circuit;
    stim::CircuitStats stats;
};

std::optional<TextExperiment> parse_text_experiment(std::string_view text) {
    if (text.size() > 1'048'576) {
        PyErr_SetString(PyExc_OverflowError, "Stim experiment exceeds 1 MiB of UTF-8 source");
        return std::nullopt;
    }
    try {
        stim::Circuit circuit(text);
        if (circuit.flat_count_operations([](const stim::CircuitInstruction &) { return 1; }) >
            experiment_limit) {
            PyErr_SetString(PyExc_OverflowError, "Stim experiment exceeds 1,000,000 expanded instructions");
            return std::nullopt;
        }
        const auto stats = circuit.compute_stats();
        if (stats.num_qubits > 4096) {
            PyErr_SetString(PyExc_OverflowError, "Stim experiment exceeds 4,096 qubits");
            return std::nullopt;
        }
        if (stim::add_saturate(stats.num_measurements,
                              stim::add_saturate(stats.num_detectors, stats.num_observables)) >
            experiment_limit) {
            PyErr_SetString(PyExc_OverflowError, "Stim experiment exceeds 1,000,000 recorded columns");
            return std::nullopt;
        }
        if (stats.num_detectors == 0) {
            PyErr_SetString(PyExc_ValueError, "Stim experiment requires at least one detector");
            return std::nullopt;
        }
        return TextExperiment{std::move(circuit), stats};
    } catch (const std::invalid_argument &error) {
        PyErr_Format(PyExc_ValueError, "invalid Stim circuit text: %s", error.what());
        return std::nullopt;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return std::nullopt;
    }
}

PyObject *validate_text_experiment(PyObject *, PyObject *args) {
    const char *text;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "s#", &text, &size)) return nullptr;
    if (!parse_text_experiment({text, size_t(size)})) return nullptr;
    Py_RETURN_NONE;
}

PyObject *prepare_text_experiment(PyObject *, PyObject *args) {
    const char *text;
    Py_ssize_t size;
    PyObject *seed;
    int direct = 0;
    if (!PyArg_ParseTuple(args, "s#O|p", &text, &size, &seed, &direct)) return nullptr;
    auto experiment = parse_text_experiment({text, size_t(size)});
    if (!experiment) return nullptr;
    try {
        stim::ErrorAnalyzer::circuit_to_detector_error_model(
            experiment->circuit.without_noise(), false, false, false, 0, false, false);
        PyObject *capsule = make_sampler(std::move(experiment->circuit), seed, direct);
        if (!capsule) return nullptr;
        return Py_BuildValue("NKK", capsule,
                             static_cast<unsigned long long>(experiment->stats.num_detectors),
                             static_cast<unsigned long long>(experiment->stats.num_observables));
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

uint64_t expanded_dem_instructions(const stim::DetectorErrorModel &model) {
    uint64_t count = 0;
    for (const auto &op : model.instructions) {
        const auto increment = op.type == stim::DemInstructionType::DEM_REPEAT_BLOCK
            ? stim::mul_saturate(expanded_dem_instructions(op.repeat_block_body(model)),
                                 op.repeat_block_rep_count())
            : 1;
        count = stim::add_saturate(count, increment);
        if (count > experiment_limit) break;
    }
    return count;
}

stim::Circuit normalize_uniform_channels(const stim::Circuit &circuit) {
    stim::Circuit normalized;
    const auto flattened = circuit.flattened();
    for (const auto &op : flattened.operations) {
        const bool one_wire = op.gate_type == stim::GateType::PAULI_CHANNEL_1;
        if ((one_wire || op.gate_type == stim::GateType::PAULI_CHANNEL_2) &&
            std::all_of(op.args.begin(), op.args.end(), [&](double p) { return p == op.args[0]; })) {
            const double probability = op.args[0] * op.args.size();
            const auto gate = one_wire ? stim::GateType::DEPOLARIZE1 : stim::GateType::DEPOLARIZE2;
            normalized.safe_append({gate, {&probability, &probability + 1}, op.targets, op.tag});
        } else {
            normalized.safe_append(op);
        }
    }
    return normalized;
}

void append_missing_declarations(stim::DetectorErrorModel &model, const stim::CircuitStats &stats) {
    std::vector<bool> detectors(stats.num_detectors);
    std::vector<bool> observables(stats.num_observables);
    for (const auto &op : model.instructions) {
        if (op.type == stim::DemInstructionType::DEM_DETECTOR) {
            for (const auto &target : op.target_data) detectors.at(target.val()) = true;
        } else if (op.type == stim::DemInstructionType::DEM_LOGICAL_OBSERVABLE) {
            for (const auto &target : op.target_data) observables.at(target.val()) = true;
        }
    }
    for (size_t k = 0; k < detectors.size(); ++k) {
        if (!detectors[k]) model.append_detector_instruction({}, stim::DemTarget::relative_detector_id(k), "");
    }
    for (size_t k = 0; k < observables.size(); ++k) {
        if (!observables[k]) model.append_logical_observable_instruction(stim::DemTarget::observable_id(k), "");
    }
}

PyObject *text_experiment_dem(PyObject *, PyObject *args) {
    const char *text;
    Py_ssize_t size;
    int decompose, normalize;
    if (!PyArg_ParseTuple(args, "s#pp", &text, &size, &decompose, &normalize)) return nullptr;
    auto experiment = parse_text_experiment({text, size_t(size)});
    if (!experiment) return nullptr;
    try {
        if (normalize) experiment->circuit = normalize_uniform_channels(experiment->circuit);
        const auto model = stim::ErrorAnalyzer::circuit_to_detector_error_model(
            experiment->circuit, decompose, false, false, 0, false, false);
        if (expanded_dem_instructions(model) > experiment_limit) {
            PyErr_SetString(PyExc_OverflowError, "Stim experiment exceeds 1,000,000 expanded instructions");
            return nullptr;
        }
        auto flat = model.flattened();
        append_missing_declarations(flat, experiment->stats);
        const auto output = flat.str();
        return PyUnicode_FromStringAndSize(output.data(), Py_ssize_t(output.size()));
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

constexpr char reader_capsule_name[] = "flagquantum.embedded_shot_reader";

struct ShotReader {
    FILE *file;
    std::unique_ptr<stim::MeasureRecordReader<width>> reader;
    size_t columns;
    bool check_padding;

    ShotReader(const char *path, const char *format, size_t nm, size_t nd, size_t no)
        : file(std::fopen(path, "rb")), columns(nm + nd + no),
          check_padding(std::strcmp(format, "b8") == 0) {
        if (!file) throw std::system_error(errno, std::generic_category(), "Cannot open shot snapshot");
        try {
            reader = stim::MeasureRecordReader<width>::make(file, parse_format(format), nm, nd, no);
        } catch (...) {
            std::fclose(file);
            file = nullptr;
            throw;
        }
    }
    ~ShotReader() { if (file) std::fclose(file); }
    void close() {
        reader.reset();
        FILE *owned = file;
        file = nullptr;
        if (owned && std::fclose(owned)) throw std::runtime_error("Cannot close shot snapshot.");
    }
    bool next(stim::simd_bits<width> &row) {
        if (!file || !reader) throw std::invalid_argument("Shot reader is closed.");
        row.clear();
        bool more = reader->start_and_read_entire_record(row);
        if (std::ferror(file)) throw std::system_error(errno, std::generic_category(), "Cannot read shot snapshot");
        if (more && check_padding && columns % 8 && (row.u8[columns / 8] >> (columns % 8)))
            throw std::invalid_argument("Nonzero b8 shot padding.");
        return more;
    }
};

void destroy_shot_reader(PyObject *capsule) {
    delete static_cast<ShotReader *>(PyCapsule_GetPointer(capsule, reader_capsule_name));
}

PyObject *open_shot_reader(PyObject *, PyObject *args) {
    const char *path, *format;
    Py_ssize_t nm, nd, no;
    if (!PyArg_ParseTuple(args, "ssnnn", &path, &format, &nm, &nd, &no)) return nullptr;
    try {
        if (nm < 0 || nd < 0 || no < 0 || nm > PY_SSIZE_T_MAX - nd || nm + nd > PY_SSIZE_T_MAX - no || nm + nd + no == 0)
            throw std::invalid_argument("Invalid shot columns.");
        // Bound codec scratch before construction and subsequent size arithmetic.
        constexpr size_t max_columns = ((64 * 1024 * 1024 - 65536) / 16384) * 1024;
        if (size_t(nm + nd + no) > max_columns)
            throw std::invalid_argument("Shot codec scratch exceeds byte limit.");
        auto owned = std::make_unique<ShotReader>(path, format, size_t(nm), size_t(nd), size_t(no));
        PyObject *capsule = PyCapsule_New(owned.get(), reader_capsule_name, destroy_shot_reader);
        if (capsule) owned.release();
        return capsule;
    } catch (const std::system_error &error) { PyErr_SetString(PyExc_OSError, error.what()); return nullptr; } catch (const std::exception &error) {
        PyErr_SetString(PyExc_ValueError, error.what()); return nullptr;
    }
}

PyObject *close_shot_reader(PyObject *, PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    auto *cursor = static_cast<ShotReader *>(PyCapsule_GetPointer(capsule, reader_capsule_name));
    if (!cursor) return nullptr;
    try { cursor->close(); Py_RETURN_NONE; }
    catch (const std::exception &error) { PyErr_SetString(PyExc_OSError, error.what()); return nullptr; }
}

PyObject *scan_shot_reader(PyObject *, PyObject *args) {
    PyObject *capsule;
    if (!PyArg_ParseTuple(args, "O", &capsule)) return nullptr;
    auto *cursor = static_cast<ShotReader *>(PyCapsule_GetPointer(capsule, reader_capsule_name));
    if (!cursor) return nullptr;
    try {
        stim::simd_bits<width> row(cursor->columns);
        size_t count = 0;
        while (cursor->next(row)) {
            if (count == size_t(PY_SSIZE_T_MAX)) throw std::invalid_argument("Shot count overflow.");
            ++count;
        }
        return PyLong_FromSize_t(count);
    } catch (const std::system_error &error) { PyErr_SetString(PyExc_OSError, error.what()); return nullptr; } catch (const std::exception &error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
}

PyObject *read_shot_reader(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t requested, first_columns;
    int packed, separate;
    if (!PyArg_ParseTuple(args, "Onppn", &capsule, &requested, &packed, &separate, &first_columns)) return nullptr;
    auto *cursor = static_cast<ShotReader *>(PyCapsule_GetPointer(capsule, reader_capsule_name));
    if (!cursor) return nullptr;
    try {
        if (requested < 0 || first_columns < 0 || size_t(first_columns) > cursor->columns)
            throw std::invalid_argument("Invalid shot read dimensions.");
        size_t a = separate ? size_t(first_columns) : cursor->columns;
        size_t b = separate ? cursor->columns - a : 0;
        size_t astride = packed ? (a + 7) / 8 : a;
        size_t bstride = packed ? (b + 7) / 8 : b;
        // Independently enforce the reviewed payload estimate at the native boundary.
        size_t p = (cursor->columns + 7) / 8;
        size_t scratch = 128 * ((cursor->columns + 1023) / 1024) * 128 + 65536;
        constexpr size_t limit = 64 * 1024 * 1024;
        if (scratch > limit || p + astride + bstride > (limit - scratch) / 4 ||
            size_t(requested) > (limit - scratch) / (4 * (p + astride + bstride)))
            throw std::invalid_argument("Shot payload exceeds byte limit.");
        PyObject *first = PyByteArray_FromStringAndSize(nullptr, requested * astride);
        if (!first) return nullptr;
        PyObject *second = PyByteArray_FromStringAndSize(nullptr, requested * bstride);
        if (!second) { Py_DECREF(first); return nullptr; }
        auto *outa = reinterpret_cast<uint8_t *>(PyByteArray_AsString(first));
        auto *outb = reinterpret_cast<uint8_t *>(PyByteArray_AsString(second));
        std::memset(outa, 0, requested * astride);
        std::memset(outb, 0, requested * bstride);
        size_t count = 0;
        try {
            stim::simd_bits<width> row(cursor->columns);
            while (count < size_t(requested) && cursor->next(row)) {
                for (size_t c = 0; c < cursor->columns; ++c) {
                    if (!row[c]) continue;
                    size_t bit = c < a ? c : c - a;
                    size_t stride = c < a ? astride : bstride;
                    uint8_t *out = c < a ? outa : outb;
                    if (packed) out[count * stride + bit / 8] |= uint8_t(1 << (bit % 8));
                    else out[count * stride + bit] = 1;
                }
                ++count;
            }
        } catch (...) { Py_DECREF(first); Py_DECREF(second); throw; }
        PyObject *result = PyTuple_New(3);
        PyObject *rows = PyLong_FromSize_t(count);
        if (!result || !rows) { Py_XDECREF(result); Py_XDECREF(rows); Py_DECREF(first); Py_DECREF(second); return nullptr; }
        PyTuple_SetItem(result, 0, first); PyTuple_SetItem(result, 1, second); PyTuple_SetItem(result, 2, rows);
        return result;
    } catch (const std::system_error &error) { PyErr_SetString(PyExc_OSError, error.what()); return nullptr; } catch (const std::exception &error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
}


constexpr char dem_capsule_name[] = "flagquantum.embedded_dem_sampler";
constexpr size_t dem_stripes = 1024;
constexpr size_t dem_limit = 64 * 1024 * 1024;

size_t dem_principal_bytes(size_t shots, const stim::DemSampler<width> &sampler,
                           bool packed, bool return_errors, bool replay, bool replay_packed) {
    size_t padded = checked_add(rounded_simd(sampler.num_detectors),
        checked_add(rounded_simd(sampler.num_observables), rounded_simd(sampler.num_errors)));
    size_t native = checked_mul(padded, dem_stripes) / 8;
    auto stride = [packed](size_t n) { return packed ? checked_add(n, 7) / 8 : n; };
    size_t columns = checked_add(stride(sampler.num_detectors), stride(sampler.num_observables));
    if (return_errors) columns = checked_add(columns, stride(sampler.num_errors));
    size_t input = replay ? checked_mul(shots,
        replay_packed ? checked_add(sampler.num_errors, 7) / 8 : sampler.num_errors) : 0;
    return checked_add(checked_add(checked_mul(native, 4), checked_mul(checked_mul(shots, columns), 3)),
        checked_add(checked_mul(input, 3), 65536));
}

void destroy_dem_sampler(PyObject *capsule) {
    delete static_cast<stim::DemSampler<width> *>(PyCapsule_GetPointer(capsule, dem_capsule_name));
}

PyObject *prepare_dem(PyObject *, PyObject *args) {
    const char *text;
    Py_ssize_t text_size;
    PyObject *seed;
    if (!PyArg_ParseTuple(args, "s#O", &text, &text_size, &seed)) return nullptr;
    try {
        if (text_size > 1024 * 1024 || std::memchr(text, 0, size_t(text_size)))
            throw std::invalid_argument("DEM text exceeds the canonical text bound.");
        stim::DetectorErrorModel model(text);
        size_t targets = 0, errors = 0;
        // The owned facade emits only flat errors and declarations. Reject raw
        // repeats/shifts before invoking counts, which may expand their values.
        for (const auto &op : model.instructions) {
            if (op.type != stim::DemInstructionType::DEM_ERROR &&
                op.type != stim::DemInstructionType::DEM_DETECTOR &&
                op.type != stim::DemInstructionType::DEM_LOGICAL_OBSERVABLE)
                throw std::invalid_argument("DEM sampling requires flat canonical instructions.");
            if (!op.tag.empty()) throw std::invalid_argument("DEM tags are not supported.");
            if (op.type == stim::DemInstructionType::DEM_ERROR) {
                if (++errors > 65536) throw std::invalid_argument("Too many DEM errors.");
                targets = checked_add(targets, op.target_data.size());
                if (targets > 262144) throw std::invalid_argument("Too many DEM targets.");
            }
            for (const auto &target : op.target_data) {
                if (target.is_separator() || target.raw_id() >= 65536)
                    throw std::invalid_argument("Invalid canonical DEM target.");
            }
        }
        size_t d = model.count_detectors(), o = model.count_observables();
        if (!d || d > 65536 || o > 65536)
            throw std::invalid_argument("Invalid DEM dimensions.");
        size_t native = checked_mul(checked_add(rounded_simd(d),
            checked_add(rounded_simd(o), rounded_simd(errors))), dem_stripes) / 8;
        if (checked_add(checked_mul(native, 4), 65536) > dem_limit)
            throw std::invalid_argument("DEM principal payload exceeds byte limit.");
        auto rng = seed == Py_None ? stim::externally_seeded_rng() : std::mt19937_64{};
        if (seed != Py_None) {
            if (PyBool_Check(seed) || !PyLong_Check(seed))
                throw std::invalid_argument("DEM seed must be an integer or None.");
            auto value = PyLong_AsUnsignedLongLong(seed);
            if (PyErr_Occurred()) return nullptr;
            rng.seed(value ^ stim::INTENTIONAL_VERSION_SEED_INCOMPATIBILITY);
        }
        auto sampler = std::make_unique<stim::DemSampler<width>>(
            std::move(model), std::move(rng), dem_stripes);
        PyObject *capsule = PyCapsule_New(sampler.get(), dem_capsule_name, destroy_dem_sampler);
        if (capsule) sampler.release();
        return capsule;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_ValueError, error.what()); return nullptr;
    }
}

PyObject *dem_table_bytes(const stim::simd_bit_table<width> &table,
                          size_t shots, size_t columns, bool packed) {
    size_t stride = packed ? checked_add(columns, 7) / 8 : columns;
    size_t bytes = checked_mul(shots, stride);
    PyObject *buffer = PyByteArray_FromStringAndSize(nullptr, Py_ssize_t(bytes));
    if (!buffer) return nullptr;
    auto *out = reinterpret_cast<uint8_t *>(PyByteArray_AsString(buffer));
    std::memset(out, 0, bytes);
    for (size_t column = 0; column < columns; ++column) {
        auto row = table[column];
        for (size_t shot = 0; shot < shots; ++shot) {
            if (packed) out[shot * stride + column / 8] |= uint8_t(bool(row[shot]) << (column % 8));
            else out[shot * stride + column] = bool(row[shot]);
        }
    }
    return buffer;
}

PyObject *sample_dem(PyObject *, PyObject *args) {
    PyObject *capsule, *replay;
    Py_ssize_t shots;
    int packed, replay_packed, return_errors;
    if (!PyArg_ParseTuple(args, "OnpOpp", &capsule, &shots, &packed, &replay,
                          &replay_packed, &return_errors)) return nullptr;
    auto *s = static_cast<stim::DemSampler<width> *>(PyCapsule_GetPointer(capsule, dem_capsule_name));
    if (!s) return nullptr;
    try {
        if (shots < 0 || size_t(shots) > dem_stripes)
            throw std::invalid_argument("DEM array calls require 0 to 1024 shots.");
        if (dem_principal_bytes(size_t(shots), *s, packed, return_errors, replay != Py_None, replay_packed) > dem_limit)
            throw std::invalid_argument("DEM principal payload exceeds byte limit.");
        if (replay != Py_None) {
            size_t stride = replay_packed ? (s->num_errors + 7) / 8 : s->num_errors;
            if (!PyByteArray_Check(replay) ||
                PyByteArray_Size(replay) != Py_ssize_t(checked_mul(size_t(shots), stride)))
                throw std::invalid_argument("Invalid DEM replay buffer.");
            auto *in = reinterpret_cast<uint8_t *>(PyByteArray_AsString(replay));
            s->err_buffer.clear();
            for (size_t e = 0; e < s->num_errors; ++e)
                for (size_t shot = 0; shot < size_t(shots); ++shot)
                    s->err_buffer[e][shot] = replay_packed ? bool(in[shot * stride + e / 8] & (1 << (e % 8)))
                                                         : bool(in[shot * stride + e]);
        }
        if (shots) s->resample(replay != Py_None);
        PyObject *d = dem_table_bytes(s->det_buffer, shots, s->num_detectors, packed);
        if (!d) return nullptr;
        PyObject *o = dem_table_bytes(s->obs_buffer, shots, s->num_observables, packed);
        if (!o) { Py_DECREF(d); return nullptr; }
        PyObject *e = return_errors ? dem_table_bytes(s->err_buffer, shots, s->num_errors, packed) : Py_None;
        if (!return_errors) Py_INCREF(e);
        if (!e) { Py_DECREF(d); Py_DECREF(o); return nullptr; }
        PyObject *result = PyTuple_New(3);
        if (!result) { Py_DECREF(d); Py_DECREF(o); Py_DECREF(e); return nullptr; }
        PyTuple_SetItem(result, 0, d); PyTuple_SetItem(result, 1, o); PyTuple_SetItem(result, 2, e);
        return result;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_ValueError, error.what()); return nullptr;
    }
}

// Files here are private staged paths; QEC owns snapshot admission and publication.
struct DemFile {
    FILE *file = nullptr;
    DemFile(const char *path, const char *mode) {
        if (path) {
            file = std::fopen(path, mode);
            if (!file) throw std::system_error(errno, std::generic_category(), "Cannot open DEM sample file");
        }
    }
    ~DemFile() { if (file) std::fclose(file); }
    void close() {
        if (!file) return;
        bool failed = std::ferror(file);
        FILE *owned = file;
        file = nullptr;
        if (std::fclose(owned) || failed) throw std::runtime_error("Cannot finish DEM sample file.");
    }
};

PyObject *write_dem(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t shots;
    const char *d, *df, *o, *of, *e, *ef, *r, *rf;
    if (!PyArg_ParseTuple(args, "Onzszszszs", &capsule, &shots, &d, &df, &o, &of, &e, &ef, &r, &rf)) return nullptr;
    auto *s = static_cast<stim::DemSampler<width> *>(PyCapsule_GetPointer(capsule, dem_capsule_name));
    if (!s) return nullptr;
    try {
        if (shots < 0) throw std::invalid_argument("DEM shots must be nonnegative.");
        auto dformat = parse_format(df), oformat = parse_format(of), eformat = parse_format(ef), rformat = parse_format(rf);
        size_t bound = 0;
        if (d) bound = checked_add(bound, shot_output_bound(shots, s->num_detectors, dformat));
        if (o) bound = checked_add(bound, shot_output_bound(shots, s->num_observables, oformat));
        if (e) bound = checked_add(bound, shot_output_bound(shots, s->num_errors, eformat));
        if (r) shot_output_bound(shots, s->num_errors, rformat);
        if (bound > 1024 * 1024 * 1024 || dem_principal_bytes(0, *s, true, false, false, false) > dem_limit)
            throw std::invalid_argument("DEM file output exceeds byte limit.");
        DemFile det(d, "wb"), obs(o, "wb"), err(e, "wb"), replay(r, "rb");
        if (shots) {
            // With no mechanisms every replay row is the same empty tuple.
            // The upstream fixed-width reader cannot infer rows from zero bytes.
            s->sample_write(size_t(shots), det.file, dformat, obs.file, oformat,
                            err.file, eformat, s->num_errors ? replay.file : nullptr, rformat);
        }
        det.close(); obs.close(); err.close(); replay.close();
        Py_RETURN_NONE;
    } catch (const std::system_error &error) {
        PyErr_SetString(PyExc_OSError, error.what()); return nullptr;
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_ValueError, error.what()); return nullptr;
    }
}

constexpr char plan_name[] = "flagquantum.stim.rounds.v1";

struct FramePlan {
    std::vector<stim::Circuit> rounds;
    std::vector<stim::CircuitStats> stats;
    size_t detectors = 0;
    size_t observables = 0;
    uint32_t lookback = 0;
};
using PlanPtr = std::shared_ptr<const FramePlan>;

struct LiveFrame {
    PlanPtr plan;
    stim::FrameSimulator<width> sim;
    fq_frame::Cursor cursor;
    char error[256]{};

    LiveFrame(PlanPtr source, size_t shots, uint64_t seed)
        : plan(std::move(source)),
          sim({}, stim::FrameSimulatorMode::STORE_EVERYTHING_TO_MEMORY, shots,
              std::mt19937_64(seed ^ stim::INTENTIONAL_VERSION_SEED_INCOMPATIBILITY)),
          cursor{this, step, shots, plan->rounds.size(), plan->detectors, plan->observables} {
        sim.m_record.max_lookback = plan->lookback;
        sim.reset_all();
    }

    static const char* step(void* state, size_t index, const fq_frame::Fault* faults,
                            size_t count, fq_frame::Rows& rows) noexcept {
        auto& self = *static_cast<LiveFrame*>(state);
        try {
            auto& sim = self.sim;
            sim.det_record.clear();
            sim.ensure_safe_to_do_circuit_with_stats(self.plan->stats.at(index));
            sim.do_circuit(self.plan->rounds[index]);
            // Apply faults after the extraction tick, in the original order.
            for (size_t i = 0; i < count; ++i) {
                stim::Circuit fault;
                fault.safe_append_ua(std::string(1, faults[i].axis) + "_ERROR", {faults[i].qubit}, 1);
                sim.safe_do_circuit(fault);
            }
            if (sim.m_record.max_lookback) {
                sim.m_record.mark_all_as_written();
            } else {
                sim.m_record.clear();
            }
            rows = {sim.det_record.storage.data.u8, sim.obs_record.data.u8, sim.det_record.stored,
                    sim.det_record.storage.num_minor_u8_padded(), sim.obs_record.num_minor_u8_padded()};
            return nullptr;
        } catch (const std::exception& e) {
            std::snprintf(self.error, sizeof(self.error), "%s", e.what());
            return self.error;
        } catch (...) {
            return "Unexpected Stim frame failure.";
        }
    }
};

PyObject* prepare_rounds(PyObject*, PyObject* args) {
    PyObject* fragments;
    if (!PyArg_ParseTuple(args, "O!", &PyTuple_Type, &fragments)) return nullptr;
    try {
        auto plan = std::make_shared<FramePlan>();
        for (Py_ssize_t i = 0; i < PyTuple_Size(fragments); ++i) {
            Py_ssize_t size;
            auto text = PyUnicode_AsUTF8AndSize(PyTuple_GetItem(fragments, i), &size);
            if (!text) return nullptr;
            plan->rounds.emplace_back(std::string_view(text, size));
            auto stats = plan->rounds.back().compute_stats();
            plan->stats.push_back(stats);
            plan->detectors = checked_add(plan->detectors, stats.num_detectors);
            plan->observables = std::max<size_t>(plan->observables, stats.num_observables);
            plan->lookback = std::max(plan->lookback, stats.max_lookback);
        }
        auto owner = std::make_unique<PlanPtr>(std::move(plan));
        auto result = PyCapsule_New(owner.get(), plan_name, [](PyObject* obj) {
            delete static_cast<PlanPtr*>(PyCapsule_GetPointer(obj, plan_name));
        });
        if (result) owner.release();
        return result;
    } catch (const std::exception& e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject* start_frame(PyObject*, PyObject* args) {
    PyObject *capsule, *seed;
    Py_ssize_t shots;
    if (!PyArg_ParseTuple(args, "OnO", &capsule, &shots, &seed)) return nullptr;
    auto plan = static_cast<PlanPtr*>(PyCapsule_GetPointer(capsule, plan_name));
    if (!plan) return nullptr;
    auto value = PyLong_AsUnsignedLongLong(seed);
    if (PyErr_Occurred()) return nullptr;
    if (shots < 1) return PyErr_Format(PyExc_ValueError, "Expected positive shot count.");
    try {
        auto live = std::make_unique<LiveFrame>(*plan, shots, value);
        auto result = PyCapsule_New(&live->cursor, fq_frame::capsule, [](PyObject* obj) {
            auto cursor = static_cast<fq_frame::Cursor*>(PyCapsule_GetPointer(obj, fq_frame::capsule));
            delete static_cast<LiveFrame*>(cursor->state);
        });
        if (result) live.release();
        return result;
    } catch (const std::exception& e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject *projection(PyObject *, PyObject *capsule) {
    auto *s = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!s) return nullptr;
    try {
        if (s->plan->direct) throw std::invalid_argument("Expected a measurement plan.");
        auto data = fq_frame::affine_records(s->circuit, s->plan->stats, s->reference);
        return PyByteArray_FromStringAndSize(reinterpret_cast<const char *>(data.data()),
                                              Py_ssize_t(data.size() * sizeof(uint32_t)));
    } catch (const std::exception &error) {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
}

PyObject *random_words(PyObject *, PyObject *args) {
    PyObject *capsule;
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "On", &capsule, &n)) return nullptr;
    auto *s = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!s) return nullptr;
    if (n <= 0 || n > (1 << 22)) {
        PyErr_SetString(PyExc_ValueError, "Invalid projection random buffer size.");
        return nullptr;
    }
    auto *buffer = PyByteArray_FromStringAndSize(nullptr, n * 4);
    if (!buffer) return nullptr;
    auto *dst = PyByteArray_AsString(buffer);
    for (Py_ssize_t i = 0; i < n; i += 2) {
        const uint64_t word = s->rng();
        std::memcpy(dst + i*4, &word, i+1 == n ? 4 : 8);
    }
    return buffer;
}

PyObject *frame_route(PyObject *, PyObject *capsule) {
    auto *s = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
    if (!s) return nullptr;
    return PyUnicode_FromString(s->plan->direct || s->selected ? "dem" :
                                s->sparse ? "sparse" : "frame");
}

PyObject *gpu_event_plan(PyObject *, PyObject *capsule) {
    try {
        fq_frame::EventTable::Bits data;
        if (PyCapsule_IsValid(capsule, dem_capsule_name)) {
            auto *s = static_cast<stim::DemSampler<width> *>(PyCapsule_GetPointer(capsule, dem_capsule_name));
            data = fq_frame::model_events(*s);
        } else {
            auto *s = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
            if (!s) return nullptr;
            data = s->plan->direct ? fq_frame::detector_events(*s->plan->direct)
                                   : fq_frame::noisy_events(s->circuit, s->plan->stats, s->reference);
        }
        return PyByteArray_FromStringAndSize(reinterpret_cast<const char *>(data.data()),
                                             Py_ssize_t(data.size() * sizeof(uint32_t)));
    } catch (const std::exception &error) {
        return PyErr_Format(PyExc_ValueError, "%s", error.what());
    }
}

PyObject *gpu_event_key(PyObject *, PyObject *capsule) {
    uint64_t key;
    if (PyCapsule_IsValid(capsule, dem_capsule_name)) {
        auto *s = static_cast<stim::DemSampler<width> *>(PyCapsule_GetPointer(capsule, dem_capsule_name));
        key = s->rng();
    } else {
        auto *s = static_cast<Sampler *>(PyCapsule_GetPointer(capsule, capsule_name));
        if (!s) return nullptr;
        key = s->rng();
    }
    return PyLong_FromUnsignedLongLong(key);
}

constexpr char pauli_capsule[] = "flagquantum.embedded_pauli_circuit";

PyObject *prepare_pauli(PyObject *, PyObject *steps) {
    const auto count = PyTuple_Size(steps);
    if (count < 0) return nullptr;
    try {
        auto circuit = std::make_unique<stim::Circuit>();
        for (Py_ssize_t k = 0; k < count; ++k) {
            auto *step = PyTuple_GetItem(steps, k);
            if (!PyTuple_Check(step) || PyTuple_Size(step) != 2)
                return PyErr_Format(PyExc_ValueError, "Expected a gate and its wires.");
            Py_ssize_t length;
            auto *name = PyUnicode_AsUTF8AndSize(PyTuple_GetItem(step, 0), &length);
            if (!name) return nullptr;
            const auto &gate = stim::GATE_DATA.at(std::string_view(name, length));
            auto *wires = PyTuple_GetItem(step, 1);
            const int arity = gate.flags & stim::GATE_TARGETS_PAIRS ? 2 : 1;
            if (!(gate.flags & stim::GATE_IS_UNITARY) || !PyTuple_Check(wires) ||
                PyTuple_Size(wires) != arity)
                return PyErr_Format(PyExc_ValueError, "Expected a one- or two-wire Clifford.");
            stim::GateTarget targets[2];
            for (int j = 0; j < arity; ++j) {
                auto wire = PyLong_AsUnsignedLong(PyTuple_GetItem(wires, j));
                if (PyErr_Occurred()) return nullptr;
                if (wire > stim::TARGET_VALUE_MASK)
                    return PyErr_Format(PyExc_ValueError, "Wire exceeds Stim's target range.");
                targets[j] = stim::GateTarget::qubit(static_cast<uint32_t>(wire));
            }
            circuit->safe_append({gate.id, {}, {targets, targets + arity}, {}});
        }
        auto *result = PyCapsule_New(circuit.get(), pauli_capsule, [](PyObject *obj) {
            delete static_cast<stim::Circuit *>(PyCapsule_GetPointer(obj, pauli_capsule));
        });
        if (result) circuit.release();
        return result;
    } catch (const std::exception &e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject *pauli_before(PyObject *, PyObject *args) {
    PyObject *handle;
    const char *letters;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "Os#", &handle, &letters, &size)) return nullptr;
    auto *circuit = static_cast<stim::Circuit *>(PyCapsule_GetPointer(handle, pauli_capsule));
    if (!circuit) return nullptr;
    try {
        stim::PauliString<width> pauli(size);
        for (Py_ssize_t i = 0; i < size; ++i) {
            switch (letters[i]) {
                case 'I': break;
                case 'X': pauli.xs[i] = true; break;
                case 'Y': pauli.xs[i] = pauli.zs[i] = true; break;
                case 'Z': pauli.zs[i] = true; break;
                default: return PyErr_Format(PyExc_ValueError, "Invalid Pauli letter.");
            }
        }
        pauli.ref().undo_circuit(*circuit);
        std::string output(size, 'I');
        for (Py_ssize_t i = 0; i < size; ++i)
            output[i] = "IXZY"[pauli.xs[i] + 2 * pauli.zs[i]];
        return Py_BuildValue("(s#i)", output.data(), size, pauli.sign ? 2 : 0);
    } catch (const std::exception &e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyMethodDef methods[] = {
    {"gpu_event_plan", gpu_event_plan, METH_O, nullptr},
    {"gpu_event_key", gpu_event_key, METH_O, nullptr},
    {"projection", projection, METH_O, nullptr},
    {"random_words", random_words, METH_VARARGS, nullptr},
    {"frame_route", frame_route, METH_O, nullptr},
    {"prepare_pauli", prepare_pauli, METH_O, nullptr},
    {"pauli_before", pauli_before, METH_VARARGS, nullptr},
    {"prepare_rounds", prepare_rounds, METH_VARARGS, nullptr},
    {"start_frame", start_frame, METH_VARARGS, nullptr},
    {"prepare_dem", prepare_dem, METH_VARARGS, nullptr},
    {"sample_dem", sample_dem, METH_VARARGS, nullptr},
    {"write_dem", write_dem, METH_VARARGS, nullptr},
    {"write_shot_records", write_shot_records, METH_VARARGS, nullptr},
    {"open_shot_reader", open_shot_reader, METH_VARARGS, nullptr},
    {"scan_shot_reader", scan_shot_reader, METH_VARARGS, nullptr},
    {"read_shot_reader", read_shot_reader, METH_VARARGS, nullptr},
    {"close_shot_reader", close_shot_reader, METH_VARARGS, nullptr},
    {"prepare_text_experiment", prepare_text_experiment, METH_VARARGS, nullptr},
    {"validate_text_experiment", validate_text_experiment, METH_VARARGS, nullptr},
    {"text_experiment_dem", text_experiment_dem, METH_VARARGS, nullptr},
    {"prepare_detector", prepare_detector, METH_VARARGS, nullptr},
    {"sample_detectors", sample_detectors, METH_VARARGS, nullptr},
    {"write_detectors", write_detectors, METH_VARARGS, nullptr},
    {"detector_error_model", detector_error_model, METH_VARARGS, nullptr},
    {"prepare_converter", prepare_converter, METH_VARARGS, nullptr},
    {"convert_records", convert_records, METH_VARARGS, nullptr},
    {"convert_file", convert_file, METH_VARARGS, nullptr},
    {"new_stream", new_stream, METH_VARARGS, nullptr},
    {"prepare_operations", prepare_operations, METH_VARARGS, nullptr},
    {"prepare", prepare, METH_VARARGS, nullptr},
    {"sample", sample, METH_VARARGS, nullptr},
    {"write_b8", write_b8, METH_VARARGS, nullptr},
    {"write_records", write_records, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_embedded_stim", nullptr, -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__embedded_stim() {
    PyObject *result = PyModule_Create(&module);
    if (result != nullptr &&
        PyModule_AddStringConstant(result, "upstream_commit",
                                   "e2fc1eca7fd21684d433aa5f10f4504ea4860d07") != 0) {
        Py_DECREF(result);
        return nullptr;
    }
    return result;
}
