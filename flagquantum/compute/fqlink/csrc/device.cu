// Experimental single-controller path. Managed rings model a producer, not DMA.
#include "dispatch.h"
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <cstring>
#include <thread>

using namespace fqlink;
namespace {
enum Phase : int { starting, idle, published, malformed, stop };
using Signal = cuda::atomic_ref<int, cuda::thread_scope_system>;

struct Context {
    alignas(8) int phase; // CUDA 12.2 atomic_ref lacks required_alignment.
    Word size, count, first, batch;
    Table table;
    Byte *rx, *tx;
};

__global__ void serve(Context *ctx) {
    Signal phase(ctx->phase);
    phase.store(idle, cuda::memory_order_release);
    for (;;) {
        int value = phase.load(cuda::memory_order_acquire);
        if (value == stop)
            return;
        if (value != published)
            continue;
        bool valid = true;
        for (Word i = 0; i < ctx->batch; ++i) {
            Word offset = ((ctx->first + i) % ctx->count) * ctx->size;
            if (!dispatch(ctx->rx + offset, ctx->tx + offset, ctx->size, ctx->table)) {
                valid = false;
                break;
            }
        }
        phase.store(valid ? idle : malformed, cuda::memory_order_release);
    }
}

int wait_for_device(Context *ctx, Phase busy) {
    Signal phase(ctx->phase);
    int value;
    while ((value = phase.load(cuda::memory_order_acquire)) == busy) {
        if (cudaStreamQuery(nullptr) != cudaErrorNotReady)
            return -2;
        std::this_thread::yield();
    }
    return value == idle ? 0 : -1;
}

void release(Context *ctx) {
    cudaFree(ctx->rx);
    cudaFree(ctx->tx);
    cudaFree(ctx);
}
} // namespace

extern "C" void *fq_open(Word size, Word count, Table table) {
    cudaDeviceProp props{};
    int watchdog = 0;
    if (cudaGetDeviceProperties(&props, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&watchdog, cudaDevAttrKernelExecTimeout, 0) != cudaSuccess ||
        !props.concurrentManagedAccess || props.major < 7 || watchdog)
        return nullptr;
    Context *ctx = nullptr;
    if (cudaMallocManaged(&ctx, sizeof(Context)) != cudaSuccess)
        return nullptr;
    *ctx = {starting, size, count, 0, 0, table, nullptr, nullptr};
    if (cudaMallocManaged(&ctx->rx, size * count) != cudaSuccess ||
        cudaMallocManaged(&ctx->tx, size * count) != cudaSuccess) {
        release(ctx);
        return nullptr;
    }
    serve<<<1, 1>>>(ctx);
    if (cudaGetLastError() != cudaSuccess || wait_for_device(ctx, starting) != 0) {
        release(ctx);
        return nullptr;
    }
    return ctx;
}

extern "C" int fq_run(void *handle, const Byte *rx, Byte *tx, Word first, Word n) {
    auto *ctx = static_cast<Context *>(handle);
    if (first >= ctx->count || n > ctx->count)
        return -1;
    ctx->first = first;
    ctx->batch = n;
    for (Word i = 0; i < n; ++i) {
        Word offset = ((first + i) % ctx->count) * ctx->size;
        std::memcpy(ctx->rx + offset, rx + offset, ctx->size);
    }
    Signal(ctx->phase).store(published, cuda::memory_order_release);
    int status = wait_for_device(ctx, published);
    if (status != 0)
        return status;
    for (Word i = 0; i < n; ++i) {
        Word offset = ((first + i) % ctx->count) * ctx->size;
        std::memcpy(tx + offset, ctx->tx + offset, ctx->size);
    }
    return 0;
}

extern "C" void fq_close(void *handle) {
    auto *ctx = static_cast<Context *>(handle);
    Signal(ctx->phase).store(stop, cuda::memory_order_release);
    cudaDeviceSynchronize();
    release(ctx);
}
