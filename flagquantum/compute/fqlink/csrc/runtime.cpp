#include "dispatch.h"

using namespace fqlink;
struct Context { Word size, count; Table table; };

// Private ctypes ABI. The worker owns a single context and dispatches batches
// in publication order, including batches crossing the end of the ring.
extern "C" void *fq_open(Word size, Word count, Table table) {
    return new Context{size, count, table};
}

extern "C" int fq_run(Context *ctx, const Byte *rx, Byte *tx, Word first, Word n) {
    if (first >= ctx->count || n > ctx->count)
        return -1;
    for (Word i = 0; i < n; ++i) {
        const auto offset = std::uint64_t((first + i) % ctx->count) * ctx->size;
        if (!dispatch(rx + offset, tx + offset, ctx->size, ctx->table))
            return -1;
    }
    return 0;
}

extern "C" void fq_close(Context *ctx) { delete ctx; }
