// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#include <cerrno>
#include <system_error>
#endif

namespace fq_frame {

// Select CPUs within the caller's cpuset. Interleave nodes for bandwidth
// or exhaust one node before the next for locality.
inline std::vector<int> cpu_order(const std::map<int, std::vector<int>> &nodes, bool spread) {
    std::vector<int> cpus;
    if (!spread) {
        for (const auto &[node, group] : nodes)
            cpus.insert(cpus.end(), group.begin(), group.end());
    } else {
        for (size_t i = 0;; ++i) {
            auto previous = cpus.size();
            for (const auto &[node, group] : nodes)
                if (i < group.size()) cpus.push_back(group[i]);
            if (cpus.size() == previous) break;
        }
    }
    return cpus;
}

inline std::vector<int> worker_cpus() {
    const char *value = std::getenv("FQ_STABILIZER_NUMA");
    if (!value || std::string_view(value) == "off") return {};
    const bool spread = std::string_view(value) == "spread";
    if (!spread && std::string_view(value) != "compact")
        throw std::invalid_argument("FQ_STABILIZER_NUMA must be off, compact or spread.");
#ifdef __linux__
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0)
        throw std::system_error(errno, std::generic_category(), "Cannot read CPU affinity");
    std::map<int, std::vector<int>> nodes;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) continue;
        int node = 0;
        const auto path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        if (access("/sys/devices/system/node/online", F_OK) == 0) {
            while (node < CPU_SETSIZE && access((path + "/node" + std::to_string(node)).c_str(), F_OK))
                ++node;
            if (node == CPU_SETSIZE) node = 0;
        }
        nodes[node].push_back(cpu);
    }
    if (nodes.empty()) throw std::runtime_error("CPU affinity mask is empty.");
    return cpu_order(nodes, spread);
#else
    throw std::invalid_argument("Stabilizer CPU affinity requires Linux.");
#endif
}

inline void pin_worker(int cpu) {
#ifdef __linux__
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0)
        throw std::system_error(errno, std::generic_category(), "Cannot bind frame worker");
#else
    throw std::logic_error("CPU affinity requires Linux.");
#endif
}
}  // namespace fq_frame
