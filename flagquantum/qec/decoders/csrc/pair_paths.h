// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <queue>
#include <stdexcept>
#include <vector>

namespace fq_pairs {

struct Arc {
    uint32_t target;
    uint32_t weight;
    uint64_t mask;
};

struct Frames {
    uint64_t base = 0;
    uint64_t first = 0;
    uint64_t second = 0;
    bool overflow = false;

    void merge(const Frames& predecessor, uint64_t mask) {
        if (overflow || predecessor.overflow) {
            overflow = true;
            return;
        }
        const auto diff = base ^ predecessor.base ^ mask;
        for (auto value : {diff, diff ^ predecessor.first, diff ^ predecessor.second}) {
            if (!value || value == first || value == second) continue;
            if (!first) first = value;
            else if (!second) second = value;
            else overflow = true;
        }
    }
};

using Row = std::array<uint32_t, 4>;
using Step = std::pair<uint32_t, uint32_t>;

// The Python reference visits equal distances in node order. Preserve that
// order and the original adjacency order so representative frames, including
// those of ambiguous paths, and the appended wide tags are byte-identical.
inline std::vector<Row> paths(const std::vector<std::vector<Arc>>& adj) {
    constexpr uint32_t inf = (1u << 30) - 1;
    const size_t size = adj.size();
    std::vector<Row> rows(size * size);
    std::map<std::pair<uint64_t, uint64_t>, uint32_t> wide;
    for (uint32_t source = 0; source < size; ++source) {
        std::vector<uint32_t> cost(size, inf);
        std::vector<Frames> frames(size);
        std::priority_queue<Step, std::vector<Step>, std::greater<Step>> queue;
        cost[source] = 0;
        queue.emplace(0, source);
        while (!queue.empty()) {
            const auto [distance, u] = queue.top();
            queue.pop();
            if (distance != cost[u]) continue;
            for (const auto& [v, weight, mask] : adj[u]) {
                const auto alt = distance + weight;
                if (alt < cost[v]) {
                    cost[v] = alt;
                    frames[v] = frames[u];
                    frames[v].base ^= mask;
                    queue.emplace(alt, v);
                } else if (alt == cost[v]) {
                    frames[v].merge(frames[u], mask);
                }
            }
        }
        for (size_t v = 0; v < size; ++v) {
            const auto& [base, first, second, overflow] = frames[v];
            uint32_t tag = static_cast<uint32_t>(first);
            if (overflow) {
                tag = UINT32_MAX;
            } else if (first >= (1ull << 31) || second) {
                auto [it, added] = wide.try_emplace(std::make_pair(first, second), rows.size());
                if (added) {
                    rows.push_back({tag, uint32_t(first >> 32), uint32_t(second), uint32_t(second >> 32)});
                }
                tag = 0u - it->second;
            }
            rows[source * size + v] = {cost[v], uint32_t(base), uint32_t(base >> 32), tag};
        }
    }
    return rows;
}

}  // namespace fq_pairs
