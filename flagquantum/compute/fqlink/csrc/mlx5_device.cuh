// Included by the optional FQLink verbs peer. One CUDA lane exclusively owns
// one ordinary mlx5 RC queue pair and its uncompressed, shared completion queue.
#pragma once
#include <infiniband/mlx5dv.h>
#include <unistd.h>
#include <set>

namespace {
using Tick = unsigned long long;

struct DeviceQueue {
    volatile Byte *sq, *rq;
    volatile mlx5_cqe64 *cq;
    volatile Word *db, *consumer;
    Byte *doorbell;
    Word sq_count, rq_count, cq_count, bf_size, number, key;
};

struct Mappings {
    std::set<uintptr_t> pages;
    ~Mappings() {
        for (auto p : pages) cudaHostUnregister(reinterpret_cast<void *>(p));
    }

    template<typename T>
    T *map(void *ptr, size_t size, bool io = false) {
        const uintptr_t page = sysconf(_SC_PAGESIZE);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        check(ptr && size && page && !(page & (page - 1)), "invalid mlx5 mapping");
        for (auto p = addr & ~(page - 1); p < addr + size; p += page) {
            if (pages.count(p)) continue; // DB records can share a page.
            gpu(cudaHostRegister(reinterpret_cast<void *>(p), page,
                cudaHostRegisterMapped | (io ? cudaHostRegisterIoMemory : 0)));
            pages.insert(p);
        }
        void *device{};
        gpu(cudaHostGetDevicePointer(&device, ptr, 0));
        check(ptr == device, "mlx5 mappings require unified addressing");
        return static_cast<T *>(device);
    }

    void validate() {
        cudaDeviceProp props{};
        gpu(cudaGetDeviceProperties(&props, 0));
        int watchdog = 0;
        gpu(cudaDeviceGetAttribute(&watchdog, cudaDevAttrKernelExecTimeout, 0));
        check(props.major >= 8 && !watchdog &&
              props.gpuDirectRDMAWritesOrdering >= cudaGPUDirectRDMAWritesOrderingOwner,
              "requires SM80+, native peer-write ordering and no watchdog");
    }

    DeviceQueue bind(Endpoint &ep) {
        mlx5dv_qp q{};
        mlx5dv_cq c{};
        mlx5dv_obj obj{};
        obj.qp.in = ep.qp;
        obj.qp.out = &q;
        obj.cq.in = ep.cq;
        obj.cq.out = &c;
        check(!mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP | MLX5DV_OBJ_CQ),
              "cannot acquire direct ownership of mlx5 queues");
        check(q.sq.stride == 64 && q.rq.stride == 16 && c.cqe_size == 64 &&
              q.rq.wqe_cnt >= 2 && q.sq.wqe_cnt >= 2 && c.cqe_cnt >= 4 &&
              q.bf.size && q.bf.reg, "unsupported mlx5 queue geometry");
        return {map<Byte>(q.sq.buf, q.sq.wqe_cnt * 64),
                map<Byte>(q.rq.buf, q.rq.wqe_cnt * 16),
                map<mlx5_cqe64>(c.buf, c.cqe_cnt * 64),
                map<Word>(q.dbrec, 8), map<Word>(c.dbrec, 4),
                map<Byte>(q.bf.reg, 2 * q.bf.size, true),
                q.sq.wqe_cnt, q.rq.wqe_cnt, c.cqe_cnt, q.bf.size,
                ep.qp->qp_num, ep.mr->lkey};
    }
};

__device__ Tick device_time() {
    Tick t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

__device__ Word network(Word v) { return __byte_perm(v, 0, 0x0123); }

__device__ void segment(volatile Word *out, Word key, Byte *address) {
    Tick ptr = reinterpret_cast<Tick>(address);
    out[0] = network(width);
    out[1] = network(key);
    out[2] = network(Word(ptr >> 32));
    out[3] = network(Word(ptr));
}

// A release store publishes preceding WQE and payload writes to the NIC.
__device__ void publish(volatile Word *dst, Word value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;"
                 :: "l"(dst), "r"(network(value)) : "memory");
}

__device__ void post_receive(const DeviceQueue &q, Buffers *buf, Word i) {
    auto wqe = reinterpret_cast<volatile Word *>(q.rq + (i % q.rq_count) * 16);
    // Every descriptor addresses the same slot. Only one request is in flight.
    if (i < q.rq_count) segment(wqe, q.key, buf->rx);
    publish(q.db, (i + 1) & 0xffff);
}

__device__ void post_send(const DeviceQueue &q, Buffers *buf, Word i) {
    auto wqe = reinterpret_cast<volatile Word *>(q.sq + (i % q.sq_count) * 64);
    Word op = network(((i & 0xffff) << 8) | MLX5_OPCODE_SEND);
    Word qp = network((q.number << 8) | 2); // control and one data segment
    wqe[0] = op;
    if (i < q.sq_count) {
        wqe[1] = qp;
        wqe[2] = network(MLX5_WQE_CTRL_CQ_UPDATE);
        wqe[3] = 0;
        segment(wqe + 4, q.key, buf->tx);
    }
    publish(q.db + 1, (i + 1) & 0xffff);
    __threadfence_system();
    Byte *reg = q.doorbell + (i & 1) * q.bf_size;
    Tick notification = (Tick(qp) << 32) | op;
    asm volatile("st.mmio.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(reg), "l"(notification) : "memory");
    __threadfence_system();
}

struct Progress {
    Word sent, received, error;
};

__device__ bool drain(const DeviceQueue &q, Progress &p, Word sends, Word receives) {
    Tick deadline = device_time() + 5000000000ULL;
    while (p.sent < sends || p.received < receives) {
        Word index = p.sent + p.received;
        auto &cqe = q.cq[index % q.cq_count];
        // The owner bit and WQE counter occupy the same aligned dword.
        static_assert(offsetof(mlx5_cqe64, wqe_counter) == 60);
        static_assert(offsetof(mlx5_cqe64, op_own) == 63);
        Word tail;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(tail) : "l"(&cqe.wqe_counter) : "memory");
        Byte status = Byte(tail >> 24);
        if ((status & 1) != ((index / q.cq_count) & 1) ||
            (status >> 4) == MLX5_CQE_INVALID) {
            if (device_time() >= deadline) {
                p.error = 1;
                return false;
            }
            continue;
        }
        Word counter = network(tail) >> 16;
        if (!(status & 0x0e) && (status >> 4) == MLX5_CQE_REQ &&
            p.sent < sends && counter == (p.sent & 0xffff)) {
            ++p.sent;
        } else if (!(status & 0x0e) && (status >> 4) == MLX5_CQE_RESP_SEND &&
                   p.received < receives && counter == (p.received & 0xffff) &&
                   network(cqe.byte_cnt) == width) {
            ++p.received;
        } else {
            p.error = 256 + status;
            return false;
        }
    }
    publish(q.consumer, (p.sent + p.received) & 0xffffff);
    return true;
}

// Arm the server before acknowledging setup to the coordinator. This avoids
// relying on the relative start times of the two SSH sessions for RNR retries.
__global__ void prime(DeviceQueue queue, Buffers *buf) {
    post_receive(queue, buf, 0);
}

__global__ void device_loop(DeviceQueue q, Buffers *buf, Table table, Word total,
                            bool client, Tick *times, Progress *out) {
    Progress p{};
    for (Word i = 0; i < total; ++i) {
        if (client) {
            process(buf, Step::prepare, i, table);
            post_receive(q, buf, i);
            Tick start = device_time();
            post_send(q, buf, i);
            if (!drain(q, p, i + 1, i + 1)) break;
            Tick end = device_time();
            if (i >= warmup) times[i - warmup] = end - start;
            process(buf, Step::verify, i, table);
        } else {
            if (!drain(q, p, i, i + 1)) break;
            process(buf, Step::respond, i, table);
            if (i + 1 < total) post_receive(q, buf, i + 1);
            post_send(q, buf, i);
        }
    }
    if (!client && !p.error) drain(q, p, total, total);
    *out = p;
}

void run_device(Endpoint &ep, DeviceQueue queue, bool client, Word count) {
    const Word total = count + warmup;
    Progress *state{};
    Tick *values{};
    gpu(cudaMalloc(&state, sizeof(Progress)));
    if (client) gpu(cudaMalloc(&values, count * sizeof(Tick)));
    device_loop<<<1, 1>>>(queue, ep.buf, ep.table, total, client, values, state);
    gpu(cudaGetLastError());
    gpu(cudaDeviceSynchronize());
    Progress p{};
    Word errors{};
    gpu(cudaMemcpy(&p, state, sizeof(p), cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(&errors, &ep.buf->errors, sizeof(errors), cudaMemcpyDeviceToHost));
    gpu(cudaFree(state));
    std::vector<Tick> times(client ? count : 0);
    if (client) {
        gpu(cudaMemcpy(times.data(), values, count * sizeof(Tick), cudaMemcpyDeviceToHost));
        gpu(cudaFree(values));
    }
    if (p.error || errors || p.sent != total || p.received != total) {
        std::cerr << "device error=" << p.error << " mismatches=" << errors
                  << " sends=" << p.sent << " receives=" << p.received << std::endl;
        throw std::runtime_error("GPU queue verification failed");
    }
    // Provider queues require a nonzero BF stride. DevX uses one NC register.
    std::cout << (queue.bf_size ? "ok device " : "ok vram ") << count
              << ' ' << p.sent << ' ' << p.received << std::endl;
    for (auto ns : times) std::cout << ns << '\n';
}
} // namespace
