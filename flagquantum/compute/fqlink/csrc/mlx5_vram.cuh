// Linux mlx5 DevX peer. All allocations belong to this process. Only the
// non-cached UAR doorbell is mapped through CUDA from outside device memory.
#pragma once
#include <array>
#include <cerrno>

namespace {
// PRM command fields use MSB-first bit offsets. Layout references:
// NVIDIA/nvshmem src/modules/transport/common/{mlx5_ifc.h,mlx5_prm.h}.
// CREATE_CQ has a 0x80-bit prefix, QP commands have a 0xc0-bit prefix.
struct Command {
    std::array<Byte, 272> in{};
    std::array<Byte, 16> out{};

    explicit Command(Word opcode) { set(0, 16, opcode); }

    void set(unsigned start, unsigned bits, Word value) {
        check(bits && bits <= 32 && start + bits <= in.size() * 8 &&
              (bits == 32 || (value >> bits) == 0), "invalid DevX field");
        for (unsigned j = 0; j < bits; ++j) {
            unsigned pos = start + j;
            if (value & (1u << (bits - 1 - j)))
                in[pos / 8] |= Byte(0x80 >> (pos % 8));
        }
    }
    void qp(unsigned offset, unsigned bits, Word value) {
        set(0xc0 + offset, bits, value);
    }
    void cq(unsigned offset, unsigned bits, Word value) {
        set(0x80 + offset, bits, value);
    }
    void fail(const char *stage) const {
        std::fprintf(stderr, "%s: errno=%d status=%u syndrome=%02x%02x%02x%02x\n",
                     stage, errno, out[0], out[4], out[5], out[6], out[7]);
        throw std::runtime_error(stage);
    }
    Word create(ibv_context *context, mlx5dv_devx_obj *&obj, const char *stage) {
        obj = mlx5dv_devx_obj_create(context, in.data(), in.size(), out.data(), out.size());
        if (!obj || out[0]) fail(stage);
        return (Word(out[9]) << 16) | (Word(out[10]) << 8) | out[11];
    }
    void transition(mlx5dv_devx_obj *obj, Word number, const char *stage) {
        set(0x48, 24, number);
        if (mlx5dv_devx_obj_modify(obj, in.data(), in.size(), out.data(), out.size()) || out[0])
            fail(stage);
    }
};

struct GpuRegion {
    static constexpr size_t page = 65536;
    Byte *allocation{}, *data{};
    mlx5dv_devx_umem *umem{};

    void allocate(ibv_context *context) {
        gpu(cudaMalloc(&allocation, 2 * page));
        data = reinterpret_cast<Byte *>((uintptr_t(allocation) + page - 1) & ~(page - 1));
        gpu(cudaMemset(data, 0, page));
        umem = mlx5dv_devx_umem_reg(context, data, page, IBV_ACCESS_LOCAL_WRITE);
        check(umem, "GPU DevX UMEM registration failed");
    }
    ~GpuRegion() {
        if (umem) mlx5dv_devx_umem_dereg(umem);
        if (allocation) cudaFree(allocation);
    }
};

struct VramQueues {
    GpuRegion work, completion, records;
    mlx5dv_devx_uar *uar{};
    mlx5dv_devx_obj *cq{}, *qp{};
    Word number{};
    static constexpr Word rq_depth = 16, sq_depth = 64, cq_depth = 128;

    ~VramQueues() {
        if (qp) mlx5dv_devx_obj_destroy(qp);
        if (cq) mlx5dv_devx_obj_destroy(cq);
        if (uar) mlx5dv_devx_free_uar(uar);
    }

    DeviceQueue create(Endpoint &ep, Mappings &maps, bool collapsed, bool blue) {
        work.allocate(ep.context);
        completion.allocate(ep.context);
        records.allocate(ep.context);
        // All entries start invalid until the NIC publishes an owner bit.
        gpu(cudaMemset(completion.data, 0xff, cq_depth * sizeof(mlx5_cqe64)));
        gpu(cudaDeviceSynchronize());
        uar = mlx5dv_devx_alloc_uar(ep.context, blue ? MLX5DV_UAR_ALLOC_TYPE_BF
                                                   : MLX5DV_UAR_ALLOC_TYPE_NC);
        check(uar && uar->reg_addr, "requested DevX UAR unavailable");
        if (blue) check(!(uintptr_t(uar->reg_addr) % 128), "unaligned BlueFlame UAR");
        Word eqn = 0;
        check(!mlx5dv_devx_query_eqn(ep.context, 0, &eqn), "DevX EQ query failed");
        mlx5dv_pd pd{};
        mlx5dv_obj obj{};
        obj.pd.in = ep.pd;
        obj.pd.out = &pd;
        check(!mlx5dv_init_obj(&obj, MLX5DV_OBJ_PD), "PD query failed");

        Command c(0x400); // CREATE_CQ, normal 64-byte entries, no compression
        c.set(0x2c0, 32, completion.umem->umem_id);
        c.set(0x2e0, 1, 1);
        c.cq(0x06, 1, 1); // doorbell record in UMEM
        // PRM CQC.cc and CQC.oi. Only a send-only queue may overwrite
        // the same completion. No receive events share this CQ.
        if (collapsed) {
            c.cq(0x0b, 1, 1);
            c.cq(0x0e, 1, 1);
        }
        c.cq(0x20, 32, records.umem->umem_id);
        c.cq(0x1e0, 32, 64); // second cache line
        c.cq(0x63, 5, 7); // log2(cq_depth)
        c.cq(0x68, 24, uar->page_id);
        c.cq(0xb8, 8, eqn);
        c.cq(0xc3, 5, 4); // 64 KiB pages
        Word cqn = c.create(ep.context, cq, "CREATE_CQ");

        Command q(0x500); // CREATE_QP, RC, dedicated receive queue
        q.set(0x840, 32, work.umem->umem_id);
        q.set(0x860, 1, 1);
        q.qp(0x13, 2, 3); // migrated
        q.qp(0x28, 24, pd.pdn);
        q.qp(0x49, 4, 4); // log2(rq_depth), 16-byte stride
        q.qp(0x51, 4, 6); // log2(sq_depth), 64-byte stride
        q.qp(0x68, 24, uar->page_id);
        q.qp(0xa3, 5, 4);
        q.qp(0x3e8, 24, cqn);
        q.qp(0x4e8, 24, cqn);
        q.qp(0x683, 1, 1);
        q.qp(0x720, 32, records.umem->umem_id);
        number = q.create(ep.context, qp, "CREATE_QP");

        Command init(0x502);
        init.qp(0x13, 2, 3);
        init.qp(0x1e8, 8, 1); // port 1
        if (ep.inbox) init.qp(0x491, 1, 1); // remote write only to registered RX
        init.transition(qp, number, "RST2INIT");
        return {work.data + rq_depth * 16, work.data,
                reinterpret_cast<mlx5_cqe64 *>(completion.data),
                reinterpret_cast<Word *>(records.data),
                reinterpret_cast<Word *>(records.data + 64),
                maps.map<Byte>(uar->reg_addr, blue ? 128 : 8, true),
                sq_depth, rq_depth, cq_depth, 0, number, ep.mr->lkey};
    }

    void connect(Endpoint &ep, int index, const ibv_qp_attr *peer = nullptr) {
        auto a = peer ? *peer : ep.exchange(index, number);
        auto ah = ibv_create_ah(ep.pd, &a.ah_attr);
        check(ah, "RoCE address resolution failed");
        mlx5dv_obj obj{};
        mlx5dv_ah path{};
        obj.ah.in = ah;
        obj.ah.out = &path;
        Command rtr(0x503);
        int status = mlx5dv_init_obj(&obj, MLX5DV_OBJ_AH);
        if (!status) {
            std::memcpy(rtr.in.data() + (0xc0 + 0x1f0) / 8, path.av->rmac, 6);
            std::memcpy(rtr.in.data() + (0xc0 + 0x140) / 8, a.ah_attr.grh.dgid.raw, 16);
        }
        ibv_destroy_ah(ah);
        check(!status, "RoCE address query failed");
        rtr.qp(0x40, 3, a.path_mtu);
        rtr.qp(0x43, 5, 30); // log_max_msg
        rtr.qp(0xa8, 24, a.dest_qp_num);
        rtr.qp(0x4a3, 5, a.min_rnr_timer);
        rtr.qp(0x108, 8, index);
        rtr.qp(0x118, 8, a.ah_attr.grh.hop_limit);
        rtr.qp(0x1d0, 16, 0xc000 | (number & 0x3fff)); // RoCEv2 UDP source
        rtr.qp(0x1e8, 8, 1);
        rtr.transition(qp, number, "INIT2RTR");
        Command rts(0x504);
        rts.qp(0x38d, 3, 5); // retry count
        rts.qp(0x390, 3, 5); // RNR retry
        rts.qp(0x100, 5, 14); // ACK timeout
        rts.transition(qp, number, "RTR2RTS");
    }
};
} // namespace
