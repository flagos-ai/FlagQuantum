// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

#include "sparse_frames.h"
#include "stim/simulators/dem_sampler.h"
#include "stim/simulators/frame_simulator.h"

namespace fq_frame {

// Each event is a set of output bits toggled together. Independent events
// with identical probability share a geometric gap distribution. Mutually
// exclusive branches instead share a categorical distribution.
struct EventTable {
    using Bits = std::vector<uint32_t>;
    using Effects = std::vector<Bits>;
    std::map<double, Effects> independent;
    Bits words;
    static constexpr size_t limit = 1u << 24;

    EventTable(size_t d, size_t o, size_t e)
        : words{uint32_t((d+7)/8), uint32_t((o+7)/8), uint32_t((e+7)/8), 0, 8, uint32_t(d), uint32_t(o), uint32_t(e)} {
        if (d > limit*2 || o > limit*2 || e > limit*2 || d+o+e > limit*2)
            throw std::invalid_argument("GPU event row exceeds workspace bound.");
    }

    void threshold(double p) {
        if (!(p >= 0 && p <= 1.000000000001)) throw std::invalid_argument("Invalid GPU event probability.");
        const auto value = uint64_t(std::round(std::ldexp(std::min(p, 1.0), 53)));
        words.push_back(uint32_t(value >> 32));
        words.push_back(uint32_t(value));
    }

    // Block: next offset, categorical flag, count, threshold pairs, absolute
    // row offsets, then the individual XOR supports. No padding targets.
    template <class Distribution, class Emit>
    void block(size_t n, bool categorical, Distribution cdf, Emit emit) {
        if (!n) return;
        const size_t pos = words.size();
        if (pos + 4 + 3*n > limit) throw std::invalid_argument("GPU event plan exceeds 64 MiB.");
        words.insert(words.end(), {0, uint32_t(categorical), uint32_t(n)});
        for (size_t j = 0; j < n; ++j) threshold(cdf(j));
        const size_t offsets = words.size();
        words.resize(offsets + n + 1);
        for (size_t j = 0; j < n; ++j) {
            words[offsets + j] = uint32_t(words.size());
            emit(j);
            if (words.size() > limit) throw std::invalid_argument("GPU event plan exceeds 64 MiB.");
        }
        words[pos] = words[offsets + n] = uint32_t(words.size());
    }

    template <class Emit>
    void gaps(double p, size_t n, Emit emit) {
        if (!(p >= 0 && p <= 1)) throw std::invalid_argument("Invalid independent probability.");
        const double scale = p == 1 ? 0 : std::log1p(-p);
        block(n, false, [&](size_t j) { return p == 1 ? 1.0 : -std::expm1((j+1)*scale); }, emit);
    }

    Bits finish() {
        for (const auto &[p, rows] : independent)
            gaps(p, rows.size(), [&](size_t j) {
                words.insert(words.end(), rows[j].begin(), rows[j].end());
            });
        words[3] = uint32_t(words.size());
        return std::move(words);
    }
};

inline EventTable::Bits detector_events(const DetectorPlan &plan) {
    EventTable events(plan.detectors, plan.observables, 0);
    for (const auto &[p, group] : plan.groups) {
        events.gaps(p, group.offsets.size()-1, [&](size_t j) {
            for (size_t k = group.offsets[j]; k < group.offsets[j+1]; ++k) {
                const auto t = group.targets[k];
                events.words.push_back(t < plan.detectors ? t : uint32_t(events.words[0]*8 + t-plan.detectors));
            }
        });
    }
    return events.finish();
}

template <size_t W>
EventTable::Bits model_events(const stim::DemSampler<W> &sampler) {
    EventTable events(sampler.num_detectors, sampler.num_observables, sampler.num_errors);
    if (sampler.num_errors > EventTable::limit/4)
        throw std::invalid_argument("Too many GPU errors.");
    uint32_t error = 0;
    sampler.model.iter_flatten_error_instructions([&](const stim::DemInstruction &op) {
        // The first target is also the canonical replay index, including p=0.
        EventTable::Bits row{8*(events.words[0]+events.words[1]) + error++};
        for (const auto &t : op.target_data) {
            if (t.is_separator()) continue;
            row.push_back(uint32_t(t.raw_id()) + (t.is_observable_id() ? 8*events.words[0] : 0));
        }
        events.independent[op.arg_data[0]].push_back(std::move(row));
    });
    return events.finish();
}

// Propagate one basis column per random initialization, post-measurement
// randomization and nonzero noise branch. Stim supplies all Clifford and
// feedback rules. Channel outcomes in one instruction are never sampled
// independently, even if their propagated supports happen to be disjoint.
template <size_t W>
EventTable::Bits noisy_events(const stim::Circuit &circuit, const stim::CircuitStats &stats,
                              const stim::simd_bits<W> &reference) {
    using G = stim::GateType;
    size_t axes = stats.num_qubits;
    for (const auto &op : circuit.operations) {
        if (op.gate_type == G::PAULI_CHANNEL_1 || op.gate_type == G::PAULI_CHANNEL_2) {
            const size_t arity = op.gate_type == G::PAULI_CHANNEL_1 ? 1 : 2;
            axes += (op.targets.size()/arity) * std::count_if(op.args.begin(), op.args.end(),
                                                            [](double p) { return p > 0; });
        } else if (op.gate_type == G::E || op.gate_type == G::ELSE_CORRELATED_ERROR) {
            ++axes;
        } else if (!op.args.empty()) {
            throw std::invalid_argument("Unsupported GPU noise instruction.");
        } else if (op.gate_type == G::M || op.gate_type == G::R) {
            axes += op.targets.size();
        } else if (!(stim::GATE_DATA[op.gate_type].flags & stim::GATE_IS_UNITARY)) {
            throw std::invalid_argument("Unsupported GPU Clifford instruction.");
        }
    }
    const size_t columns = stats.num_measurements;
    if (!columns || !axes || columns > 65536 || axes > 65536 ||
        axes * (2 * stats.num_qubits + columns) > (1u << 26))
        throw std::invalid_argument("GPU noise projection exceeds workspace bound.");
    stim::FrameSimulator<W> sim(stats, stim::FrameSimulatorMode::STORE_MEASUREMENTS_TO_MEMORY,
                                axes, std::mt19937_64{});
    sim.guarantee_anticommutation_via_frame_randomization = false;
    sim.reset_all();
    struct Branch { size_t axis; double probability; };
    std::vector<std::vector<Branch>> choices;
    std::vector<bool> noise(axes);
    size_t next = stats.num_qubits;
    for (size_t q = 0; q < next; ++q) sim.z_table[q][q] = true;
    auto inject = [&](size_t q, unsigned pauli) {
        if (pauli == 1 || pauli == 2) sim.x_table[q][next] ^= true;
        if (pauli == 2 || pauli == 3) sim.z_table[q][next] ^= true;
    };
    double remaining = 0;
    bool chain = false;
    for (const auto &op : circuit.operations) {
        if (op.gate_type == G::E || op.gate_type == G::ELSE_CORRELATED_ERROR) {
            if (op.gate_type == G::E) {
                remaining = 1;
                choices.emplace_back();
                chain = true;
            } else if (!chain) {
                throw std::invalid_argument("Orphan correlated error.");
            }
            for (auto t : op.targets)
                inject(t.qubit_value(), t.is_x_target() ? 1 : t.is_y_target() ? 2 : 3);
            choices.back().push_back({next, remaining*op.args[0]});
            remaining *= 1-op.args[0];
            noise[next++] = true;
            continue;
        }
        chain = false;
        if (op.gate_type == G::PAULI_CHANNEL_1 || op.gate_type == G::PAULI_CHANNEL_2) {
            const size_t arity = op.gate_type == G::PAULI_CHANNEL_1 ? 1 : 2;
            for (size_t t = 0; t < op.targets.size(); t += arity) {
                choices.emplace_back();
                for (size_t k = 1; k <= op.args.size(); ++k) {
                    if (op.args[k-1] == 0) continue;
                    if (arity == 2) inject(op.targets[t].qubit_value(), k/4);
                    inject(op.targets[t+arity-1].qubit_value(), k%4);
                    choices.back().push_back({next, op.args[k-1]});
                    noise[next++] = true;
                }
            }
            continue;
        }
        sim.do_gate(op);
        if (op.gate_type == G::M || op.gate_type == G::R) {
            for (const auto &t : op.targets) {
                auto row = sim.z_table[t.qubit_value()];
                row.clear();
                row[next++] = true;
            }
        }
    }
    EventTable events(columns, 0, 0);
    EventTable::Effects supports(axes);
    size_t cells = 0;
    for (size_t col = 0; col < columns; ++col) {
        if (reference[col]) events.words.push_back(uint32_t(col));
        auto record = sim.m_record.storage[col];
        for (size_t j = 0; j < axes; ++j) {
            if (!record[j]) continue;
            if (++cells > (1u << 22)) throw std::invalid_argument("GPU noise support too large.");
            supports[j].push_back(uint32_t(col));
        }
    }
    events.words[4] = uint32_t(events.words.size());
    for (size_t i = 0; i < axes; ++i)
        if (!noise[i] && !supports[i].empty()) events.independent[0.5].push_back(std::move(supports[i]));
    for (const auto &choice : choices) {
        if (choice.empty()) continue;
        if (choice.size() == 1) {
            const auto &b = choice.front();
            if (!supports[b.axis].empty()) events.independent[b.probability].push_back(std::move(supports[b.axis]));
            continue;
        }
        double cumulative = 0;
        events.block(choice.size(), true, [&](size_t j) {
            return cumulative += choice[j].probability;
        }, [&](size_t j) {
            const auto &row = supports[choice[j].axis];
            events.words.insert(events.words.end(), row.begin(), row.end());
        });
    }
    return events.finish();
}
}  // namespace fq_frame
