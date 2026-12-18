// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace fq_frame {
inline constexpr char capsule[] = "flagquantum.stim.frame.v1";

struct Fault {
    size_t round;
    char axis;
    uint32_t qubit;
};

// Both exports are owned by the simulator, in detector/observable-major
// order with SIMD-padded shot rows. Valid only until the following step.
struct Rows {
    const uint8_t* detectors;
    const uint8_t* observables;
    size_t count;
    size_t detector_stride;
    size_t observable_stride;
};

// Keep Stim's SIMD types and allocator entirely inside the producing DSO.
struct Cursor {
    void* state;
    const char* (*step)(void*, size_t, const Fault*, size_t, Rows&) noexcept;
    size_t shots;
    size_t rounds;
    size_t detectors;
    size_t observables;
    size_t position = 0;
    size_t consumed = 0;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
};
}  // namespace fq_frame
