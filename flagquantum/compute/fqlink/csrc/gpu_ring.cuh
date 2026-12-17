#pragma once

#include "dispatch.h"
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace fqlink {
using Tick = unsigned long long;

// One producer and one consumer. The producer retires replies in order
// before reusing a slot. All control words live in device memory.
struct alignas(64) Slot {
    alignas(8) Word ready;
    Byte rx[header + 1];
    Byte tx[header + 1];
    Tick sent;
};

using Flag = cuda::atomic_ref<Word, cuda::thread_scope_device>;

__device__ inline Tick now() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ inline void wait_for(Slot &slot, Word value) {
    Flag flag(slot.ready);
    while (flag.load(cuda::memory_order_acquire) != value)
        __nanosleep(32);
}

__device__ inline void publish(Slot &slot, Word value) {
    Flag(slot.ready).store(value, cuda::memory_order_release);
}

template<bool Forward>
__device__ void service(Slot *slots, Word depth, Word total, Table table) {
    for (Word i = 0; i < total; ++i) {
        Slot &slot = slots[i % depth];
        wait_for(slot, 1);
        if constexpr (Forward) {
            for (Word j = 0; j < sizeof(slot.rx); ++j)
                slot.tx[j] = slot.rx[j];
        } else {
            // The emulator constructs valid requests. A malformed frame must
            // still release its slot so the controller can report failure.
            if (!dispatch(slot.rx, slot.tx, sizeof(slot.rx), table))
                store(slot.tx, 0);
        }
        publish(slot, 0);
    }
}
} // namespace fqlink
