// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <vector>
#include "stim/simulators/error_analyzer.h"

namespace fq_frame {

// Bernoulli locations in increasing order. Compare the gap against the
// remaining interval before integer conversion, even for subnormal p.
template <class Hit>
void locations(double p, size_t trials, std::mt19937_64 &rng, Hit hit) {
    if (p == 0) return;
    if (!(p > 0 && p <= 1)) throw std::invalid_argument("Invalid fault probability.");
    if (p == 1) {
        for (size_t i = 0; i < trials; ++i) hit(i);
        return;
    }
    const double scale = std::log1p(-p);
    size_t i = 0;
    while (i < trials) {
        const double gap = std::log1p(-std::generate_canonical<double, 53>(rng)) / scale;
        if (!(gap < double(trials - i))) break;
        i += static_cast<size_t>(gap);
        hit(i++);
    }
}

// Each independent mechanism toggles all its targets together. Never split a
// correlated mechanism at a graphlike decomposition separator.
struct DetectorPlan {
    struct Group {
        std::vector<size_t> offsets{0};
        std::vector<uint32_t> targets;
    };
    std::map<double, Group> groups;
    size_t detectors;
    size_t observables;

    DetectorPlan(const stim::Circuit &circuit, const stim::CircuitStats &stats) {
        detectors = stats.num_detectors;
        observables = stats.num_observables;
        if (detectors > 1000000 || observables > 1000000)
            throw std::invalid_argument("Too many detector columns for direct sampling.");
        auto model = stim::ErrorAnalyzer::circuit_to_detector_error_model(
            circuit, false, true, false, 0, false, false);
        size_t cells = 0;
        model.iter_flatten_error_instructions([&](const stim::DemInstruction &op) {
            const double p = op.arg_data[0];
            if (p == 0) return;
            if (!(p > 0 && p <= 1)) throw std::invalid_argument("Invalid DEM probability.");
            cells += 1 + op.target_data.size();
            if (cells > 16000000 || groups.size() > 65536)
                throw std::invalid_argument("Direct DEM support exceeds the sampling budget.");
            auto &group = groups[p];
            for (const auto &target : op.target_data) {
                if (target.is_separator()) continue;
                const bool det = target.is_relative_detector_id();
                if (target.raw_id() >= (det ? detectors : observables))
                    throw std::invalid_argument("DEM target outside circuit.");
                group.targets.push_back(uint32_t(target.raw_id() + (det ? 0 : detectors)));
            }
            group.offsets.push_back(group.targets.size());
        });
    }

    void sample(size_t shots, std::mt19937_64 &rng, uint8_t *det, uint8_t *obs) const {
        std::memset(det, 0, shots * detectors);
        std::memset(obs, 0, shots * observables);
        for (const auto &[p, g] : groups) {
            const size_t n = g.offsets.size() - 1;
            if (shots > std::numeric_limits<size_t>::max() / n)
                throw std::overflow_error("Too many DEM trials.");
            locations(p, shots * n, rng, [&](size_t index) {
                const auto shot = index / n;
                const auto fault = index % n;
                for (size_t k = g.offsets[fault]; k < g.offsets[fault + 1]; ++k) {
                    auto t = g.targets[k];
                    if (t < detectors) det[shot * detectors + t] ^= 1;
                    else obs[shot * observables + (t - detectors)] ^= 1;
                }
            });
        }
    }
};

// Union bound on flip density, including propagation through fanout.
// Call only after checking the basis-preserving gate set.
inline bool low_density(const stim::Circuit &circuit, size_t qubits) {
    using G = stim::GateType;
    std::vector<double> rates(qubits);
    for (const auto &op : circuit.operations) {
        for (size_t k = 0; k < op.targets.size(); ++k) {
            auto &r = rates[op.targets[k].qubit_value()];
            switch (op.gate_type) {
                case G::PAULI_CHANNEL_1:
                    r += op.args[0] + op.args[1];
                    if (r > 0.01) return false;
                    break;
                case G::R: r = 0; break;
                case G::CX: case G::CY:
                    if ((rates[op.targets[++k].qubit_value()] += r) > 0.01) return false;
                    break;
                case G::SWAP: std::swap(r, rates[op.targets[++k].qubit_value()]); break;
                default: break;
            }
        }
    }
    return true;
}

// Within this basis-preserving subset Z components can never reach a Z
// readout. Keep sorted shot indices for the X component relative to the
// noiseless reference. Never admit feedback or basis-changing gates here.
inline bool sparse_eligible(const stim::Circuit &circuit) {
    using G = stim::GateType;
    for (const auto &op : circuit.operations) {
        switch (op.gate_type) {
            case G::I: case G::X: case G::Y: case G::Z: case G::S: case G::S_DAG:
            case G::CZ: case G::CX: case G::CY: case G::SWAP: case G::R: case G::M:
                if (!op.args.empty()) return false;
                break;
            case G::PAULI_CHANNEL_1:
                if (op.args[0] + op.args[1] > 0.01) return false;
                break;
            default: return false;
        }
        for (const auto &t : op.targets)
            if (!t.is_qubit_target() || t.is_inverted_result_target()) return false;
    }
    return true;
}

template <class Reference>
void sparse_measure(const stim::Circuit &circuit, const Reference &reference,
                    size_t shots, size_t stride, bool packed, uint8_t *out,
                    std::mt19937_64 &rng) {
    using G = stim::GateType;
    using Hits = std::vector<size_t>;
    std::vector<Hits> frame(circuit.count_qubits());
    Hits errors, scratch;
    auto toggle = [&](Hits &dst, const Hits &src) {
        if (src.empty()) return;
        scratch.clear();
        std::set_symmetric_difference(dst.begin(), dst.end(), src.begin(), src.end(),
                                      std::back_inserter(scratch));
        dst.swap(scratch);
    };
    std::memset(out, 0, shots * stride);
    size_t column = 0;
    for (const auto &op : circuit.operations) {
        for (size_t k = 0; k < op.targets.size(); ++k) {
            auto &x = frame[op.targets[k].qubit_value()];
            switch (op.gate_type) {
                case G::CX: case G::CY:
                    toggle(frame[op.targets[++k].qubit_value()], x);
                    break;
                case G::SWAP:
                    x.swap(frame[op.targets[++k].qubit_value()]);
                    break;
                case G::R: x.clear(); break;
                case G::PAULI_CHANNEL_1:
                    errors.clear();
                    locations(op.args[0] + op.args[1], shots, rng,
                              [&](size_t shot) { errors.push_back(shot); });
                    toggle(x, errors);
                    break;
                case G::M: {
                    const size_t offset = packed ? column / 8 : column;
                    const uint8_t mask = packed ? uint8_t(1 << (column % 8)) : 1;
                    if (reference[column])
                        for (size_t s = 0; s < shots; ++s) out[s * stride + offset] |= mask;
                    for (size_t s : x) out[s * stride + offset] ^= mask;
                    ++column;
                    break;
                }
                default: break;  // All other admitted gates preserve X support.
            }
        }
    }
}
}  // namespace fq_frame
