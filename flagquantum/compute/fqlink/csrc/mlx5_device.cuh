// Included by the optional FQLink verbs peer. One CUDA lane exclusively owns
// one ordinary mlx5 RC queue pair and its uncompressed, shared completion queue.
#pragma once
#include <infiniband/mlx5dv.h>
#include <unistd.h>
#include <set>

namespace {
using Tick = unsigned long long;

enum class Submission { ordinary, collapsed, early_system, early_gpu };

struct DeviceQueue {
    volatile Byte *sq, *rq;
    volatile mlx5_cqe64 *cq;
    volatile Word *db, *consumer;
    Byte *doorbell;
    Word sq_count, rq_count, cq_count, bf_size, number, key;
    Tick remote{};
    Word rkey{};
    Submission submission{};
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

// Dependent reads measure one GPU lane's load-to-use cost. This does not
// read NIC registers or estimate the NIC's peer DMA time.
constexpr Word chain_size = 4096, chain_stride = 32;
__global__ void chase(const Word *chain, Tick *result) {
    Word index = 0;
    for (int pass = 0; pass < 2; ++pass) {
        Tick start = device_time();
        for (Word j = 0; j < chain_size; ++j) {
            asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                         : "=r"(index) : "l"(chain + index) : "memory");
        }
        // Consume the final result before reading the timer.
        if (index != 0) { *result = 0; return; }
        if (pass) *result = device_time() - start;
    }
}

void probe_reads() {
    Word *host{}, *mapped{}, *local{};
    Tick *result{};
    constexpr size_t bytes = chain_stride * chain_size * sizeof(Word);
    gpu(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
    gpu(cudaHostGetDevicePointer(&mapped, host, 0));
    gpu(cudaMalloc(&local, bytes));
    gpu(cudaMalloc(&result, sizeof(Tick)));
    std::memset(host, 0, bytes);
    for (Word i = 0; i < chain_size; ++i)
        host[i * chain_stride] = ((i + 137) % chain_size) * chain_stride;
    gpu(cudaMemcpy(local, host, bytes, cudaMemcpyHostToDevice));
    for (Word *ptr : {local, mapped}) {
        chase<<<1, 1>>>(ptr, result);
        gpu(cudaGetLastError());
        Tick elapsed{};
        gpu(cudaMemcpy(&elapsed, result, sizeof(Tick), cudaMemcpyDeviceToHost));
        check(elapsed > 0, "invalid dependent read chain");
        std::cout << elapsed << ' ';
    }
    std::cout << chain_size << std::endl;
    gpu(cudaFree(result));
    gpu(cudaFree(local));
    gpu(cudaFreeHost(host));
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

struct Trace {
    Tick before_mmio, after_mmio;
};

template<bool Write = false, bool Profile = false>
__device__ void post_send(const DeviceQueue &q, Buffers *buf, Word i, Trace *trace = nullptr) {
    auto wqe = reinterpret_cast<volatile Word *>(q.sq + (i % q.sq_count) * 64);
    Word op = network(((i & 0xffff) << 8) | (Write ? MLX5_OPCODE_RDMA_WRITE : MLX5_OPCODE_SEND));
    Word qp = network((q.number << 8) | (Write ? 3 : 2));
    wqe[0] = op;
    if (i < q.sq_count) {
        wqe[1] = qp;
        wqe[2] = network(MLX5_WQE_CTRL_CQ_UPDATE);
        wqe[3] = 0;
        if constexpr (Write) {
            wqe[4] = network(Word(q.remote >> 32));
            wqe[5] = network(Word(q.remote));
            wqe[6] = network(q.rkey);
            wqe[7] = 0;
        }
        segment(wqe + (Write ? 8 : 4), q.key, buf->tx);
    }
    publish(q.db + 1, (i + 1) & 0xffff);
    __threadfence_system();
    Byte *reg = q.doorbell + (i & 1) * q.bf_size;
    Tick notification = (Tick(qp) << 32) | op;
    if constexpr (Profile) trace->before_mmio = device_time();
    asm volatile("st.mmio.relaxed.sys.global.u64 [%0], %1;"
                 :: "l"(reg), "l"(notification) : "memory");
    __threadfence_system();
    if constexpr (Profile) trace->after_mmio = device_time();
}

// Two WQEBBs hold the control, optional remote address and a 64-byte
// inline frame. Keep a full batch within the SQ and retire its last write
// before reusing any of its entries, including the final partial batch.
constexpr Word signal_interval = 16;

__host__ __device__ Word signals(Word posted, Word total) {
    return posted / signal_interval + (posted == total && posted % signal_interval != 0);
}

__global__ void prime_ring(DeviceQueue q, Buffers *buf) {
    // One outstanding RPC. All receives can share a slot. WRITE_IMM consumes
    // an RQ credit as well, although the remote address selects the buffer.
    for (Word i = 0; i < q.rq_count; ++i)
        segment(reinterpret_cast<volatile Word *>(q.rq + i * 16), q.key, buf->rx);
    publish(q.db, q.rq_count);
}

// Alternating one-byte benchmarks have a 24-byte header and zero padding.
// Tag every 16-bit fragment. Tags are never zero and adjacent rounds differ,
// including at wrap. Only one outstanding call can update the inbox.
__device__ Word round_tag(Word i) { return ((i % 65535) + 1) << 16; }

// The first MMIO write starts the fetch. Repeat the same notification
// after publishing the producer record for NIC recovery. Only one lane
// owns the SQ, doorbell, record and GPU-resident inline payload.
template<bool GpuScope>
__device__ void ring_nc(Byte *reg, Tick value) {
    if constexpr (GpuScope) {
        asm volatile("fence.acq_rel.gpu;\n"
                     "st.mmio.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(reg), "l"(value) : "memory");
    } else {
        asm volatile("fence.acq_rel.sys;\n"
                     "st.mmio.relaxed.sys.global.u64 [%0], %1;"
                     :: "l"(reg), "l"(value) : "memory");
    }
}

template<bool GpuScope>
__device__ void early_notify(const DeviceQueue &q, Word next, Tick value) {
    ring_nc<GpuScope>(q.doorbell, value);
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(q.db + 1), "r"(network(next & 0xffff)) : "memory");
    ring_nc<GpuScope>(q.doorbell, value);
}

__device__ void notify_send(const DeviceQueue &q, Word next, Word qp, Word op) {
    Tick notification = (Tick(qp) << 32) | op;
    if (q.submission == Submission::early_gpu)
        return early_notify<true>(q, next, notification);
    if (q.submission == Submission::early_system)
        return early_notify<false>(q, next, notification);
    // Preserve WQE -> producer -> NC doorbell ordering. Acquire/release
    // system fences order MMIO without a sequentially consistent total order.
    publish(q.db + 1, next & 0xffff);
    asm volatile("fence.acq_rel.sys;\n"
                 "st.mmio.relaxed.sys.global.u64 [%0], %1;\n"
                 "fence.acq_rel.sys;" :: "l"(q.doorbell), "l"(notification) : "memory");
}

template<bool Immediate, bool Poll = false>
__device__ void submit_frame(const DeviceQueue &q, Buffers *buf, Word i, Word total,
                            Word received) {
    // Return eight credits at once, before the next peer can exhaust the RQ.
    if (!Poll && received && !(received % 8)) q.db[0] = network((received + q.rq_count) & 0xffff);
    const Word producer = 2 * i;
    auto wqe = reinterpret_cast<volatile Word *>(q.sq + (producer % q.sq_count) * 64);
    constexpr bool remote = Immediate || Poll;
    const Word opcode = Poll ? MLX5_OPCODE_RDMA_WRITE :
                        Immediate ? MLX5_OPCODE_RDMA_WRITE_IMM : MLX5_OPCODE_SEND;
    const Word op = network(((producer & 0xffff) << 8) | opcode);
    const Word qp = network((q.number << 8) | (remote ? 7 : 6));
    const bool signal = !((i + 1) % signal_interval) || i + 1 == total;
    wqe[0] = op;
    wqe[1] = qp;
    wqe[2] = signal ? network(MLX5_WQE_CTRL_CQ_UPDATE) : 0;
    wqe[3] = Immediate ? network(i) : 0;
    if constexpr (remote) {
        wqe[4] = network(Word(q.remote >> 32));
        wqe[5] = network(Word(q.remote));
        wqe[6] = network(q.rkey);
        wqe[7] = 0;
    }
    constexpr Word offset = remote ? 8 : 4;
    wqe[offset] = network(MLX5_INLINE_SEG | width);
    #pragma unroll
    for (Word j = 0; j < width / 4; ++j) {
        if constexpr (Poll) {
            wqe[offset + 1 + j] = round_tag(i) | Word(buf->tx[2*j]) |
                                  (Word(buf->tx[2*j + 1]) << 8);
        } else {
            wqe[offset + 1 + j] = load(buf->tx + 4 * j);
        }
    }

    notify_send(q, producer + 2, qp, op);
}

struct Progress {
    Word sent, received, error, updates;
    Tick cycles, elapsed;
};

// Exactly one signaled WQE can be outstanding. The previous batch
// retired before this one was submitted, so equality suffices even at
// 16-bit rollover. The counter is the first of two SQ blocks per frame.
__device__ bool drain_latest(const DeviceQueue &q, Progress &p, Word sends,
                             Word receives, Word total) {
    if (receives || sends != p.sent + 1) { p.error = 5; return false; }
    const Word limit = sends * signal_interval;
    const Word expected = (2 * ((limit < total ? limit : total) - 1)) & 0xffff;
    const Tick deadline = device_time() + 5000000000ULL;
    do {
        Word tail;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                     : "=r"(tail) : "l"(&q.cq[0].wqe_counter) : "memory");
        const Word opcode = tail >> 28;
        if (opcode == MLX5_CQE_INVALID) continue;
        if (opcode != MLX5_CQE_REQ || (tail & 0x0e000000u)) {
            p.error = 256 + (tail >> 24);
            return false;
        }
        if ((network(tail) >> 16) == expected) {
            ++p.sent;
            return true;
        }
    } while (device_time() < deadline);
    p.error = 1;
    return false;
}

template<bool Inline = false, bool Immediate = false, Word Blocks = 2>
__device__ bool drain(const DeviceQueue &q, Progress &p, Word sends, Word receives,
                      Word total = 0) {
    if constexpr (Inline && !Immediate && Blocks == 2) {
        if (q.submission != Submission::ordinary)
            return drain_latest(q, p, sends, receives, total);
    }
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
        Word expected = p.sent;
        if constexpr (Inline) {
            Word end = (p.sent + 1) * signal_interval;
            expected = Blocks * ((end < total ? end : total) - 1);
        }
        constexpr Word reply = Immediate ? MLX5_CQE_RESP_WR_IMM : MLX5_CQE_RESP_SEND;
        if (!(status & 0x0e) && (status >> 4) == MLX5_CQE_REQ &&
            p.sent < sends && counter == (expected & 0xffff)) {
            ++p.sent;
        } else if (!(status & 0x0e) && (status >> 4) == reply &&
                   (!Immediate || network(cqe.imm_inval_pkey) == p.received) &&
                   p.received < receives && counter == (p.received & 0xffff) &&
                   network(cqe.byte_cnt) == width) {
            ++p.received;
        } else {
            p.error = 256 + status;
            return false;
        }
    }
    if (!Inline || (p.sent + p.received) % 32 < 2 || p.received == total)
        publish(q.consumer, (p.sent + p.received) & 0xffffff);
    return true;
}

// Arm the server before acknowledging setup to the coordinator. This avoids
// relying on the relative start times of the two SSH sessions for RNR retries.
__global__ void prime(DeviceQueue queue, Buffers *buf) {
    post_receive(queue, buf, 0);
}

// A tagged 64-byte slot makes partial arrivals detectable without assuming
// that a particular word becomes visible last. Every word changes each round.
__device__ bool check_slot(Buffers *buf, Word i, bool polling) {
    Tick deadline = device_time() + 5000000000ULL;
    do {
        Word mismatch = 0;
        #pragma unroll
        for (Word j = 0; j < width; j += 4) {
            Word value;
            asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                         : "=r"(value) : "l"(buf->rx + j) : "memory");
            mismatch |= value ^ ((i + 1) * width + j);
        }
        if (!mismatch) return true;
    } while (polling && device_time() < deadline);
    return false;
}

template<bool Write>
__global__ void loopback(DeviceQueue q, Buffers *buf, Word total, bool client,
                         Tick *times, Progress *out) {
    Progress p{};
    for (Word i = 0; i < total; ++i) {
        if (client) {
            for (Word j = 0; j < width; j += 4)
                store(buf->tx + j, (i + 1) * width + j);
            if (!Write) post_receive(q, buf, i);
        } else {
            if (!Write && !drain(q, p, i, i + 1)) break;
            if (Write && !check_slot(buf, i, true)) { p.error = 2; break; }
            // The peer cannot advance until it receives this exact slot.
            // Keep TX distinct so a later RX cannot overwrite a retry.
            if (Write) asm volatile("fence.acq_rel.sys;" ::: "memory");
            memcpy(buf->tx, buf->rx, width);
            if (!Write && i + 1 < total) post_receive(q, buf, i + 1);
        }
        Tick start = device_time();
        post_send<Write>(q, buf, i);
        if (Write || client) {
            if (!drain(q, p, i + 1, Write ? 0 : i + 1)) break;
        }
        if (client) {
            if (Write && !check_slot(buf, i, true)) { p.error = 2; break; }
            Tick end = device_time();
            if (!Write && !check_slot(buf, i, false)) { p.error = 2; break; }
            if (i >= warmup) times[i - warmup] = end - start;
        }
    }
    if (!Write && !client && !p.error) drain(q, p, total, total);
    *out = p;
}

__device__ bool read_frame(const Byte *inbox, Byte *frame, Word i) {
    static_assert(header + 1 <= width / 2);
    Tick deadline = device_time() + 5000000000ULL;
    do {
        Word mismatch = 0;
        #pragma unroll
        for (Word j = 0; j < width / 4; ++j) {
            Word value;
            asm volatile("ld.relaxed.sys.global.u32 %0, [%1];"
                         : "=r"(value) : "l"(inbox + 4*j) : "memory");
            mismatch |= (value & 0xffff0000u) ^ round_tag(i);
            // Decode this snapshot, never reread a separately observed slot.
            frame[2*j] = Byte(value);
            frame[2*j + 1] = Byte(value >> 8);
        }
        if (!mismatch) return true;
    } while (device_time() < deadline);
    return false;
}

// Both non-inline transports use one registered TX slot per unretired
// write. The signaled tail must complete before its batch can be reused.
__device__ Word *stage_frame(Word *storage, const Byte *tx, Word i) {
    Word *slot = storage + (i % signal_interval) * (width / sizeof(Word));
    #pragma unroll
    for (Word j = 0; j < width / 4; ++j)
        slot[j] = round_tag(i) | Word(tx[2*j]) | (Word(tx[2*j+1]) << 8);
    return slot;
}

struct StagedQueue {
    DeviceQueue q;
    Word *storage;
};

template<bool Immediate, bool Poll>
__device__ void submit_frame(const StagedQueue &queue, Buffers *buf, Word i,
                            Word total, Word) {
    static_assert(Poll && !Immediate);
    auto &q = queue.q;
    Word *slot = stage_frame(queue.storage, buf->tx, i);
    auto wqe = reinterpret_cast<volatile Word *>(q.sq + (i % q.sq_count) * 64);
    Word op = network(((i & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    Word qp = network((q.number << 8) | 3);
    bool signal = (i + 1) % signal_interval == 0 || i + 1 == total;
    wqe[0] = op;
    wqe[1] = qp;
    wqe[2] = signal ? network(MLX5_WQE_CTRL_CQ_UPDATE) : 0;
    wqe[3] = 0;
    wqe[4] = network(Word(q.remote >> 32));
    wqe[5] = network(Word(q.remote));
    wqe[6] = network(q.rkey);
    wqe[7] = 0;
    segment(wqe + 8, q.key, reinterpret_cast<Byte *>(slot));
    notify_send(q, i + 1, qp, op);
}

template<bool Batched, bool Immediate = false>
__device__ bool drain(const StagedQueue &queue, Progress &p, Word sends, Word receives, Word total) {
    static_assert(Batched && !Immediate);
    return drain<true, false, 1>(queue.q, p, sends, receives, total);
}

} // namespace
#ifdef FQLINK_DOCA
#include "doca_rpc.cuh"
#endif

namespace {
#include "mlx5_push.cuh"

template<bool Immediate, bool Poll = false, bool Packed = false, bool Blue = false,
         bool Profile = false, bool Loopback = false, class Queue>
__global__ void batched_rpc(Queue q, Buffers *buf, Table table, Word total,
                           bool client, Tick *times, Progress *out, Word first = 0,
                           bool correlate = false) {
    Progress p{};
    p.sent = first / signal_interval;
    static_assert(!Loopback || (Blue && !Profile));
    static_assert(!Profile || Blue);
    static_assert(!Blue || Packed);
    static_assert(!Packed || Poll);
    Buffers scratch{};
    Buffers *local = Packed ? &scratch : buf;
    Byte frame[width]{};
    Tick start_ns = 0, start_cycles = 0;
    Tick previous_ns = 0, previous_cycles = 0;
    for (Word i = first; i < total; ++i) {
        if (i == first + warmup) {
            start_ns = device_time();
            start_cycles = clock64();
        }
        Trace trace{};
        Tick start{}, handled{};
        if (client) {
            process(local, Step::prepare, i, table);
            start = device_time();
            if constexpr (Packed) submit_packed<Blue, Profile>(q, local->tx, i, total, trace);
            else submit_frame<Immediate, Poll>(q, buf, i, total, p.received);
        }
        const Word required = signals(i + Word(client), total);
        if constexpr (Poll) {
            if (required > p.sent && !drain<true>(q, p, required, 0, total)) break;
            if (!(Packed ? read_packed(buf->rx, frame, i) : read_frame(buf->rx, frame, i))) { p.error = 3; break; }
            ++p.updates;
        } else if (!drain<true, Immediate>(q, p, required, i + 1, total)) break;
        if (client) {
            Tick end = device_time();
            if (i >= first + warmup) {
                if constexpr (Profile) {
                    Tick *row = times + (i - first - warmup) * 4;
                    row[0] = end - start;
                    row[1] = trace.before_mmio - start;
                    row[2] = trace.after_mmio - trace.before_mmio;
                    row[3] = end - trace.after_mmio;
                } else times[i - first - warmup] = end - start;
            }
            if constexpr (Loopback) {
                #pragma unroll
                for (Word j = 0; j < width / 2; ++j)
                    if (frame[j] != local->tx[j]) ++local->errors;
            } else process(local, Step::verify, i, table, Poll ? frame : nullptr);
        } else {
            if constexpr (Profile) start = device_time();
            if constexpr (Loopback) {
                memcpy(local->tx, frame, width / 2);
            } else if constexpr (Packed) {
                // Only the first 25 bytes are meaningful. Leave the rest
                // zero, and dispatch through the same one-byte handlers.
                if (load(frame + 8) != 1 ||
                    !dispatch(frame, local->tx, header + 1, table))
                    ++local->errors;
                if constexpr (Profile) handled = device_time();
            } else process(local, Step::respond, i, table, Poll ? frame : nullptr);
            if constexpr (Packed) submit_packed<Blue, Profile>(q, local->tx, i, total, trace);
            else submit_frame<Immediate, Poll>(q, buf, i, total, p.received);
            if constexpr (Profile) {
                if (correlate) {
                    Tick cycles = clock64();
                    if (i >= first + warmup) {
                        Tick *row = times + (i - first - warmup) * 3;
                        row[0] = trace.after_mmio - start;
                        row[1] = trace.after_mmio - previous_ns;
                        row[2] = cycles - previous_cycles;
                    }
                    previous_ns = trace.after_mmio;
                    previous_cycles = cycles;
                } else if (i >= first + warmup) {
                    Tick *row = times + (i - first - warmup) * 4;
                    row[0] = trace.after_mmio - start;
                    row[1] = handled - start;
                    row[2] = trace.before_mmio - handled;
                    row[3] = trace.after_mmio - trace.before_mmio;
                }
            }
        }
    }
    if (!client && !p.error)
        drain<true, Immediate>(q, p, signals(total, total), Poll ? 0 : total, total);
    p.cycles = clock64() - start_cycles;
    p.elapsed = device_time() - start_ns;
    if constexpr (Packed) buf->errors = local->errors;
    *out = p;
}

// Client columns: RTT, WQE + first fence, MMIO + trailing fence, CQ wait.
// Server columns: dispatch, receive rearm, WQE + first fence, MMIO + fence.
template<bool Profile>
__global__ void device_loop(DeviceQueue q, Buffers *buf, Table table, Word total,
                            bool client, Tick *times, Progress *out) {
    Progress p{};
    for (Word i = 0; i < total; ++i) {
        Trace trace{};
        if (client) {
            process(buf, Step::prepare, i, table);
            post_receive(q, buf, i);
            Tick start = device_time();
            post_send<false, Profile>(q, buf, i, &trace);
            if (!drain(q, p, i + 1, i + 1)) break;
            Tick end = device_time();
            if (i >= warmup) {
                Tick *row = times + (i - warmup) * (Profile ? 4 : 1);
                row[0] = end - start;
                if constexpr (Profile) {
                    row[1] = trace.before_mmio - start;
                    row[2] = trace.after_mmio - trace.before_mmio;
                    row[3] = end - trace.after_mmio;
                }
            }
            process(buf, Step::verify, i, table);
        } else {
            if (!drain(q, p, i, i + 1)) break;
            Tick start{}, handled{}, armed{};
            if constexpr (Profile) start = device_time();
            process(buf, Step::respond, i, table);
            if constexpr (Profile) handled = device_time();
            if (i + 1 < total) post_receive(q, buf, i + 1);
            if constexpr (Profile) armed = device_time();
            post_send<false, Profile>(q, buf, i, &trace);
            if constexpr (Profile) {
                if (i >= warmup) {
                    Tick *row = times + (i - warmup) * 4;
                    row[0] = handled - start;
                    row[1] = armed - handled;
                    row[2] = trace.before_mmio - armed;
                    row[3] = trace.after_mmio - trace.before_mmio;
                }
            }
        }
    }
    if (!client && !p.error) drain(q, p, total, total);
    *out = p;
}

template<class Queue>
void run_device(Buffers *buf, Table table, Queue queue, bool client, Word count,
                const std::string &bench, Word first = 0, bool probe = false,
                bool correlate = false) {
    check(!correlate || (!probe && !client && bench == "bf_rpc"), "invalid trace mode");
    check(!first || (!client && bench == "bf_rpc" && first % signal_interval == 0),
          "invalid continuation");
    const Word total = first + count + warmup;
    const bool profile = bench == "breakdown" || bench == "doorbell" || bench == "bf_profile";
    const Word columns = correlate ? 3 : (profile ? 4 : (client ? 1 : 0));
    std::vector<Tick> times(count * columns);
    Progress *state{};
    Tick *values{};
    gpu(cudaMalloc(&state, sizeof(Progress)));
    if (columns) gpu(cudaMalloc(&values, times.size() * sizeof(Tick)));
    constexpr bool staged = !std::is_same_v<Queue, DeviceQueue>;
    const bool poll = staged || polling_rpc(bench);
    if constexpr (staged)
        batched_rpc<false, true><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else if (bench == "bf_loopback")
        batched_rpc<false, true, true, true, false, true><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else if (bench == "bf_profile" || correlate)
        batched_rpc<false, true, true, true, true><<<1, 1>>>(queue, buf, table, total, client, values, state, first, correlate);
    else if (bench == "bf_rpc")
        batched_rpc<false, true, true, true><<<1, 1>>>(queue, buf, table, total, client, values, state, first);
    else if (bench == "packed_rpc")
        batched_rpc<false, true, true><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else if (poll)
        batched_rpc<false, true><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else if (bench == "write_rpc")
        batched_rpc<true><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else if (bench == "inline_rpc")
        batched_rpc<false><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else if (bench == "write")
        loopback<true><<<1, 1>>>(queue, buf, total, client, values, state);
    else if (bench == "loopback")
        loopback<false><<<1, 1>>>(queue, buf, total, client, values, state);
    else if (profile)
        device_loop<true><<<1, 1>>>(queue, buf, table, total, client, values, state);
    else
        device_loop<false><<<1, 1>>>(queue, buf, table, total, client, values, state);
    gpu(cudaGetLastError());
    gpu(cudaDeviceSynchronize());
    Progress p{};
    Word errors{};
    gpu(cudaMemcpy(&p, state, sizeof(p), cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(&errors, &buf->errors, sizeof(errors), cudaMemcpyDeviceToHost));
    gpu(cudaFree(state));
    if (columns) {
        gpu(cudaMemcpy(times.data(), values, times.size() * sizeof(Tick), cudaMemcpyDeviceToHost));
        gpu(cudaFree(values));
    }
    const bool fast = poll || bench == "inline_rpc" || bench == "write_rpc";
    const Word expected = fast ? signals(total, total) : total;
    if (p.error || errors || p.sent != expected || p.updates != (poll ? total - first : 0) ||
        p.received != (poll || bench == "write" ? 0 : total)) {
        std::cerr << "device error=" << p.error << " mismatches=" << errors
                  << " sends=" << p.sent << " receives=" << p.received << std::endl;
        throw std::runtime_error("GPU queue verification failed");
    }
    if (probe) return;
    p.sent -= first / signal_interval;
    // Provider queues require a nonzero BF stride. DevX uses one NC register.
    bool mapped = false;
    if constexpr (!staged) mapped = queue.bf_size != 0;
    std::cout << (mapped ? "ok device " : "ok vram ") << count
              << (bench == "rpc" ? "" : " " + bench)
              << ' ' << p.sent << ' ' << p.received << std::endl;
    if (fast) std::cout << p.cycles << ' ' << p.elapsed << ' ' << p.updates << std::endl;
    if (correlate) {
        // Read the entire bounded query before writing to avoid pipe backpressure.
        Word n{};
        check(bool(std::cin >> n) && n <= 4096 && n <= count, "invalid trace count");
        std::vector<Word> sequences(n);
        for (auto &seq : sequences)
            check(bool(std::cin >> seq) && seq >= first + warmup && seq < total,
                  "trace sequence outside task");
        for (auto seq : sequences) {
            auto row = times.data() + (seq - first - warmup) * columns;
            std::cout << seq << ' ' << row[0] << ' ' << row[1] << ' ' << row[2] << '\n';
        }
        return;
    }
    if (client && bench == "bf_rpc" && count > 100000) {
        report_latency(times);
        return;
    }
    for (size_t i = 0; i < times.size(); ++i)
        std::cout << times[i] << ((i + 1) % columns ? ' ' : '\n');
}
} // namespace
