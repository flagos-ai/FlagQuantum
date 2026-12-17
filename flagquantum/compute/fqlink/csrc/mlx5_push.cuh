// Included inside mlx5_device.cuh. Same wire format as poll_rpc. The
// optimized path is specialized for serialized, one-byte RPCs on SM90.
#pragma once

struct alignas(128) InlineWork {
    Word words[32];
};

template<bool Blue, bool Profile>
__device__ void submit_packed(const DeviceQueue &q, const Byte *tx, Word i, Word total, Trace &trace) {
    const Word producer = 2 * i;
    InlineWork work{};
    Word *w = work.words;
    w[0] = network(((producer & 0xffff) << 8) | MLX5_OPCODE_RDMA_WRITE);
    w[1] = network((q.number << 8) | 7);
    if ((i + 1) % signal_interval == 0 || i + 1 == total)
        w[2] = network(MLX5_WQE_CTRL_CQ_UPDATE);
    w[4] = network(Word(q.remote >> 32));
    w[5] = network(Word(q.remote));
    w[6] = network(q.rkey);
    w[8] = network(MLX5_INLINE_SEG | width);
    #pragma unroll
    for (Word j = 0; j < width / 4; ++j)
        w[9 + j] = round_tag(i) | Word(tx[2*j]) | (Word(tx[2*j+1]) << 8);

    // A complete, aligned copy in the SQ permits the NIC to refetch on
    // recovery. The two-block WQE never straddles the end of the ring.
    auto sq = reinterpret_cast<InlineWork *>(const_cast<Byte *>(q.sq));
    sq[(producer % q.sq_count) / 2] = work;
    const Tick notification = (Tick(w[1]) << 32) | w[0];
    if constexpr (Blue) {
#if __CUDA_ARCH__ >= 900 && CUDA_VERSION >= 12000
        __shared__ InlineWork shared;
        shared = work;
        Word src = __cvta_generic_to_shared(&shared);
        if constexpr (Profile) trace.before_mmio = device_time();
        // Make shared writes visible to the async proxy. Complete the
        // push before reusing shared storage or issuing the recovery DB.
        asm volatile("fence.proxy.async.shared::cta;\n"
                     "fence.acq_rel.gpu;\n"
                     "cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 128;\n"
                     "cp.async.bulk.commit_group;"
                     :: "l"(q.doorbell), "r"(src) : "memory");
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                     :: "l"(q.db + 1), "r"(network((producer + 2) & 0xffff)) : "memory");
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        ring_nc<true>(q.doorbell, notification);
        if constexpr (Profile) trace.after_mmio = device_time();
#else
        asm volatile("trap;");
#endif
    } else {
        early_notify<true>(q, producer + 2, notification);
    }
}

__device__ bool read_packed(const Byte *inbox, Byte *frame, Word i) {
    const Word tag = round_tag(i);
    const Tick deadline = device_time() + 5000000000ULL;
    do {
        Word mismatch = 0;
        #pragma unroll
        for (Word j = 0; j < width / 16; ++j) {
            Word v[4];
            asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                         : "l"(inbox + 16*j) : "memory");
            #pragma unroll
            for (Word k = 0; k < 4; ++k) {
                mismatch |= (v[k] ^ tag) & 0xffff0000u;
                frame[8*j + 2*k] = Byte(v[k]);
                frame[8*j + 2*k + 1] = Byte(v[k] >> 8);
            }
        }
        if (!mismatch) return true;
    } while (device_time() < deadline);
    return false;
}
