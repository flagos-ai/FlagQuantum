#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define FQ_DEVICE __host__ __device__
#else
#define FQ_DEVICE
#endif

namespace fqlink {
using Byte = std::uint8_t;
using Word = std::uint32_t;
constexpr Word header = 24;
constexpr Word request = 0x43555152;
constexpr Word response = 0x43555153;

// The two device entry points are compiled in. Registration assigns wire IDs.
struct Table {
    Word echo_id;
    Word vote_id;
    Word enabled;
};

FQ_DEVICE inline Word load(const Byte *p) {
    return Word(p[0]) | Word(p[1]) << 8 | Word(p[2]) << 16 | Word(p[3]) << 24;
}

FQ_DEVICE inline void store(Byte *p, Word value) {
    for (unsigned i = 0; i < 4; ++i)
        p[i] = Byte(value >> (8 * i));
}

// Source and destination are distinct fixed-size slots. Never publish a
// malformed request as a successful response or expose a previous result.
FQ_DEVICE inline bool dispatch(const Byte *rx, Byte *tx, Word size, Table table) {
    if (size < header || load(rx) != request || load(rx + 8) > size - header)
        return false;
    const Word id = load(rx + 4);
    const Word length = load(rx + 8);
    int status = 0;
    Word result = 0;
    if ((table.enabled & 1) && id == table.echo_id) {
        result = length;
        for (Word i = 0; i < length; ++i)
            tx[header + i] = rx[header + i];
    } else if ((table.enabled & 2) && id == table.vote_id) {
        if (length != 1) {
            status = -2;
        } else {
            unsigned count = 0;
            for (unsigned i = 0; i < 5; ++i)
                count += (rx[header] >> i) & 1;
            tx[header] = count >= 3;
            result = 1;
        }
    } else {
        status = -1;
    }
    store(tx, response);
    store(tx + 4, Word(status));
    store(tx + 8, result);
    for (Word i = 12; i < header; ++i)
        tx[i] = rx[i];
    for (Word i = header + result; i < size; ++i)
        tx[i] = 0;
    return true;
}
} // namespace fqlink
