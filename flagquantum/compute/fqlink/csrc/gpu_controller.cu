// Finite device-only experiment. Two resident warps avoid depending on
// concurrent kernel scheduling. One lane per warp implements a serial endpoint.
#include "gpu_ring.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace fqlink;
namespace {
struct Stats {
    Tick elapsed;
    Word failures;
};

__device__ void submit(Slot &slot, Word id, Word sequence) {
    store(slot.rx, request);
    store(slot.rx + 4, id);
    store(slot.rx + 8, 1);
    store(slot.rx + 12, sequence);
    store(slot.rx + 16, ~sequence);
    store(slot.rx + 20, 0x01020304);
    slot.rx[header] = Byte(sequence & 31);
    slot.sent = now();
    publish(slot, 1);
}

template<bool Forward>
__global__ void run(Slot *slots, Word depth, Word total, Table table,
                    bool vote, Tick *samples, Stats *stats) {
    if (threadIdx.x == 32) {
        service<Forward>(slots, depth, total, table);
        return;
    }
    if (threadIdx.x != 0)
        return;
    Word id = vote ? table.vote_id : table.echo_id;
    Word failures = 0;
    Tick begin = now();
    for (Word i = 0; i < depth; ++i)
        submit(slots[i], id, i);
    for (Word i = 0; i < total; ++i) {
        Slot &slot = slots[i % depth];
        wait_for(slot, 0);
        samples[i] = now() - slot.sent;
        const Byte *tx = slot.tx;
        Word value = i & 31;
        if (vote && !Forward)
            value = __popc(value) >= 3;
        if (load(tx) != (Forward ? request : response) ||
            load(tx + 4) != (Forward ? id : 0) || load(tx + 8) != 1 ||
            load(tx + 12) != i || load(tx + 16) != ~i ||
            load(tx + 20) != 0x01020304 || tx[header] != value)
            ++failures;
        if (i + depth < total)
            submit(slot, id, i + depth);
    }
    *stats = {now() - begin, failures};
}

#define CHECK(call) do { \
    cudaError_t error = (call); \
    if (error != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(error)); \
        return 1; \
    } \
} while (0)

template<bool Forward>
int measure(Word depth, Word n, Table table, bool vote) {
    Slot *slots;
    Tick *timings;
    Stats *stats;
    const Word warmup = 256;
    CHECK(cudaMalloc(&slots, depth * sizeof(Slot)));
    CHECK(cudaMalloc(&timings, (n + warmup) * sizeof(Tick)));
    CHECK(cudaMalloc(&stats, sizeof(Stats)));
    CHECK(cudaMemset(slots, 0, depth * sizeof(Slot)));
    Stats record{};
    for (Word count : {warmup, n}) {
        run<Forward><<<1,64>>>(slots, depth, count, table, vote, timings, stats);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(&record, stats, sizeof(record), cudaMemcpyDeviceToHost));
        if (record.failures || !record.elapsed) {
            std::fprintf(stderr, "%u invalid replies, elapsed=%llu\n",
                         record.failures, record.elapsed);
            return 1;
        }
    }
    std::vector<Tick> output(n + 1);
    CHECK(cudaMemcpy(output.data(), timings, n * sizeof(Tick), cudaMemcpyDeviceToHost));
    output[n] = record.elapsed;
    CHECK(cudaFree(stats));
    CHECK(cudaFree(timings));
    CHECK(cudaFree(slots));
    return std::fwrite(output.data(), sizeof(Tick), n + 1, stdout) == n + 1 ? 0 : 1;
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 7)
        return 2;
    Word depth = std::strtoul(argv[1], nullptr, 10);
    Word n = std::strtoul(argv[2], nullptr, 10);
    if (!depth || depth > 256 || depth > n || n > 1000000)
        return 2;
    Table table{Word(std::strtoul(argv[3], nullptr, 10)),
                Word(std::strtoul(argv[4], nullptr, 10)), 3};
    cudaDeviceProp props{};
    int watchdog = 0;
    CHECK(cudaGetDeviceProperties(&props, 0));
    CHECK(cudaDeviceGetAttribute(&watchdog, cudaDevAttrKernelExecTimeout, 0));
    if (props.major < 7 || watchdog) {
        std::fprintf(stderr, "requires SM70+ and no kernel watchdog\n");
        return 1;
    }
    if (argv[5][0] == 'f')
        return measure<true>(depth, n, table, false);
    return measure<false>(depth, n, table, argv[6][0] == 'm');
}
