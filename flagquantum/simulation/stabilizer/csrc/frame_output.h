// Copyright 2026 FlagQuantum Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "frame_affinity.h"
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <future>
#include <random>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) || defined(__AVX512BW__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace fq_frame {

// Expand LSB-first packed records to canonical bool bytes, including the tail.
inline void unpack(const uint8_t *src, uint8_t *dst, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON)
    const uint8x16_t mask = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    for (; i + 16 <= n; i += 16) {
        auto bytes = vcombine_u8(vdup_n_u8(src[i/8]), vdup_n_u8(src[i/8+1]));
        vst1q_u8(dst+i, vshrq_n_u8(vtstq_u8(bytes, mask), 7));
    }
#elif defined(__AVX512BW__)
    for (; i + 64 <= n; i += 64) {
        uint64_t bits;
        std::memcpy(&bits, src+i/8, 8);
        _mm512_storeu_si512(dst+i, _mm512_maskz_set1_epi8(bits, 1));
    }
#elif defined(__AVX2__)
    const auto mask = _mm256_set1_epi64x(static_cast<int64_t>(UINT64_C(0x8040201008040201)));
    for (; i + 32 <= n; i += 32) {
        int bits;
        std::memcpy(&bits, src+i/8, 4);
        auto bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits),
            _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0));
        auto matches = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, mask), mask);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst+i),
                            _mm256_and_si256(matches, _mm256_set1_epi8(1)));
    }
#elif defined(__SSE2__)
    const auto mask = _mm_set1_epi64x(static_cast<int64_t>(UINT64_C(0x8040201008040201)));
    for (; i + 16 <= n; i += 16) {
        auto bytes = _mm_unpacklo_epi64(_mm_set1_epi8(src[i/8]), _mm_set1_epi8(src[i/8+1]));
        auto matches = _mm_cmpeq_epi8(_mm_and_si128(bytes, mask), mask);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst+i), _mm_and_si128(matches, _mm_set1_epi8(1)));
    }
#endif
    for (; i < n; ++i) dst[i] = (src[i/8] >> (i%8)) & 1;
}

template <class Table>
void write_rows(const Table &table, uint8_t *out, size_t shots, size_t columns, bool packed) {
    if (!columns || !shots) return;
    const size_t stride = packed ? (columns + 7) / 8 : columns;
    for (size_t s = 0; s < shots; ++s) {
        auto *row = out + s * stride;
        if (packed) {
            std::memcpy(row, table[s].u8, stride);
            if (columns % 8) row[stride-1] &= (1u << (columns % 8)) - 1;
        } else {
            unpack(table[s].u8, row, columns);
        }
    }
}

// Detector tables are column-major. Probe a bounded set of words to choose
// between sparse scatter and dense transpose. Both branches emit every hit.
template <class Table>
void write_events(const Table &table, uint8_t *out, size_t shots, size_t columns) {
    if (!columns || !shots) return;
    size_t hits = 0;
    const size_t probes = std::min(columns, size_t(32));
    for (size_t i = 0; i < probes; ++i)
        hits += std::popcount(table[i * (columns / probes)].u64[0]);
    if (columns >= 16 && shots >= 64 && hits > probes * 2) {
        write_rows(table.transposed(), out, shots, columns, false);
        return;
    }
    std::memset(out, 0, shots * columns);
    for (size_t c = 0; c < columns; ++c) {
        const auto row = table[c];
        for (size_t s = 0; s < shots; s += 64) {
            uint64_t word = row.u64[s/64];
            if (shots-s < 64) word &= (uint64_t(1) << (shots-s)) - 1;
            while (word) {
                out[(s + std::countr_zero(word)) * columns + c] = 1;
                word &= word - 1;
            }
        }
    }
}

// Partition whole 1024-shot blocks so padding stays within the frame budget.
// Workers only access immutable circuit data and disjoint output rows. Keep
// the parent RNG unchanged on failure and join all tasks before returning.
template <class Run>
void batches(size_t shots, size_t threads, const std::vector<int> &cpus, std::mt19937_64 &rng, Run run) {
    const size_t blocks = 1 + (shots-1) / 1024;
    if (!cpus.empty()) threads = std::min(threads, cpus.size());
    const size_t count = std::min(threads, shots / 2048);
    if (count < 2) {
        if (cpus.empty()) run(0, shots, rng);
        else std::async(std::launch::async, [&] {
            pin_worker(cpus.front());
            run(0, shots, rng);
        }).get();
        return;
    }
    auto parent = rng;
    std::vector<std::future<void>> tasks;
    tasks.reserve(count-1);
    for (size_t i = 0; i < count; ++i) {
        size_t start = (blocks * i / count) * 1024;
        size_t end = i+1 == count ? shots : (blocks * (i+1) / count) * 1024;
        auto work = [&, i, start, end, seed = parent()] {
            if (!cpus.empty()) pin_worker(cpus[i]);
            std::mt19937_64 local(seed);
            run(start, end-start, local);
        };
        if (i+1 == count && cpus.empty()) work();
        else tasks.emplace_back(std::async(std::launch::async, work));
    }
    for (auto &task : tasks) task.get();
    rng = parent;
}
}  // namespace fq_frame
