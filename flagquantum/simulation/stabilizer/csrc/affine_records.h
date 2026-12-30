// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>
#include "stim/simulators/frame_simulator.h"

namespace fq_frame {

// For a noiseless Clifford circuit the record is affine in the independent
// Z-frame randomizations at initialization, measurements and resets. Evaluate
// all basis directions together using Stim's exact gate/feedback rules.
template <size_t W>
std::vector<uint32_t> affine_records(const stim::Circuit &circuit,
                                     const stim::CircuitStats &stats,
                                     const stim::simd_bits<W> &reference) {
    using G = stim::GateType;
    const size_t columns = stats.num_measurements;
    size_t coins = stats.num_qubits;
    for (const auto &op : circuit.operations) {
        const auto flags = stim::GATE_DATA[op.gate_type].flags;
        if (!op.args.empty() || (!(flags & stim::GATE_IS_UNITARY) &&
                                  op.gate_type != G::M && op.gate_type != G::R))
            throw std::invalid_argument("GPU records require noiseless Cliffords, M and R.");
        if (op.gate_type == G::M || op.gate_type == G::R) coins += op.targets.size();
    }
    if (!columns || !coins || coins > 65536 || columns > 65536 ||
        coins * (2 * stats.num_qubits + columns) > (1u << 27))
        throw std::invalid_argument("GPU record projection exceeds its workspace limit.");

    stim::FrameSimulator<W> sim(stats, stim::FrameSimulatorMode::STORE_MEASUREMENTS_TO_MEMORY,
                                coins, std::mt19937_64{});
    sim.guarantee_anticommutation_via_frame_randomization = false;
    sim.reset_all();
    for (size_t q = 0; q < stats.num_qubits; ++q) sim.z_table[q][q] = true;
    size_t next = stats.num_qubits;
    for (const auto &op : circuit.operations) {
        sim.do_gate(op);
        if (op.gate_type == G::M || op.gate_type == G::R) {
            for (const auto &target : op.targets) {
                auto row = sim.z_table[target.qubit_value()];
                row.clear();
                row[next++] = true;
            }
        }
    }

    // Header: used random words, column count, absolute row offsets.
    // Each row starts with a reference bit, then (word index, XOR mask) pairs.
    std::vector<uint32_t> plan(columns + 3);
    plan[1] = uint32_t(columns);
    std::vector<uint32_t> used((coins + 31) / 32);
    for (size_t col = 0; col < columns; ++col) {
        plan[2 + col] = uint32_t(plan.size());
        plan.push_back(reference[col] ? 1 : 0);
        const auto row = sim.m_record.storage[col];
        for (size_t j = 0; j < used.size(); ++j) {
            const auto bits = uint32_t(row.u64[j / 2] >> (32 * (j % 2)));
            if (!bits) continue;
            if (!used[j]) used[j] = ++plan[0];
            plan.push_back(used[j] - 1);
            plan.push_back(bits);
        }
    }
    plan[2 + columns] = uint32_t(plan.size());
    return plan;
}
}  // namespace fq_frame
