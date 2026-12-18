// Optional comparison using NVIDIA-DOCA/gpunetio and its example resource
// helpers. No vendor socket, CPU proxy, SDK install or system tuning.
#pragma once
#include <doca_gpunetio_dev_verbs_qp.cuh>
#include <doca_gpunetio_dev_verbs_cq.cuh>
#include "verbs_common.h"

namespace {
constexpr auto gpu_db = DOCA_GPUNETIO_VERBS_NIC_HANDLER_GPU_SM_DB;
constexpr auto exclusive = DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_EXCLUSIVE;
struct DocaQueue {
    doca_gpu_dev_verbs_qp *qp{};
    Word *staging{};
    Tick remote{};
    Word local_key{}, remote_key{};
};

// The native Write WQE references registered memory. Keep each slot alive
// until the signaled tail retires the batch, including the last short batch.
template<bool Immediate, bool Poll>
__device__ void submit_frame(const DocaQueue &q, Buffers *buf, Word i, Word total, Word) {
    static_assert(Poll && !Immediate);
    Word *slot = stage_frame(q.staging, buf->tx, i);
    const bool signal = (i + 1) % signal_interval == 0 || i + 1 == total;
    auto flags = signal ? DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE
                        : DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_ERROR_UPDATE;
    auto *wqe = doca_gpu_dev_verbs_get_wqe_ptr(q.qp, i);
    doca_gpu_dev_verbs_wqe_prepare_write(q.qp, wqe, uint16_t(i), MLX5_OPCODE_RDMA_WRITE,
        flags, 0, q.remote, q.remote_key, reinterpret_cast<Tick>(slot), q.local_key, width);
    doca_gpu_dev_verbs_submit<exclusive, DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU, gpu_db>(
        q.qp, uint64_t(i) + 1);
}

template<bool Batched, bool Immediate = false>
__device__ bool drain(const DocaQueue &q, Progress &p, Word sends, Word receives, Word total) {
    static_assert(Batched && !Immediate);
    Word end = sends * signal_interval;
    if (receives || sends != p.sent + 1 ||
        doca_gpu_dev_verbs_poll_cq_collapsed_at<exclusive>(q.qp, (end < total ? end : total) - 1)) {
        p.error = 4;
        return false;
    }
    ++p.sent;
    return true;
}

struct DocaPeer {
    verbs_config cfg{};
    verbs_resources resources{};
    DocaQueue queue{};
    Buffers *buf{};
    ibv_mr *tx{}, *rx{};
    bool created{};

    ~DocaPeer() {
        if (resources.qp) {
            doca_gpu_verbs_destroy_qp_hl(resources.qp);
            resources.qp = nullptr;
        }
        if (rx) ibv_dereg_mr(rx);
        if (tx) ibv_dereg_mr(tx);
        if (queue.staging) cudaFree(queue.staging);
        if (buf) cudaFree(buf);
        if (created) destroy_verbs_resources(&resources);
    }

    void open(const char *nic, int index, bool client, Word count) {
        char pci[32]{};
        gpu(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
        cfg.gpu_pcie_addr = pci;
        cfg.nic_device_name = nic;
        cfg.gid_index = index;
        cfg.is_server = !client;
        cfg.cuda_threads = resources.cuda_threads = 1;
        cfg.num_iters = resources.num_iters = count + warmup;
        cfg.nic_handler = resources.nic_handler = gpu_db;
        resources.conn_socket = -1;
        resources.cq_collapsed = 1;
        check(create_verbs_resources(&cfg, &resources) == DOCA_SUCCESS, "DOCA QP setup failed");
        created = true;
        check(resources.nic_handler == gpu_db && !resources.qp->qp_gverbs->cpu_proxy,
              "DOCA GPU doorbell required");
        auto a = Endpoint::exchange_on(resources.verbs_context, index, resources.local_qp_number);
        resources.remote_qp_number = a.dest_qp_num;
        std::memcpy(resources.remote_gid.raw, a.ah_attr.grh.dgid.raw, 16);
        check(connect_verbs_qp(&resources) == DOCA_SUCCESS, "DOCA connect failed");
        check(doca_gpu_verbs_get_qp_dev(resources.qp->qp_gverbs, &queue.qp) == DOCA_SUCCESS,
              "DOCA device QP unavailable");

        gpu(cudaMalloc(&buf, sizeof(Buffers)));
        gpu(cudaMalloc(&queue.staging, width * signal_interval));
        gpu(cudaMemset(buf, 0, sizeof(Buffers)));
        gpu(cudaDeviceSynchronize());
        tx = ibv_reg_mr(resources.verbs_pd, queue.staging, width * signal_interval,
                        IBV_ACCESS_LOCAL_WRITE);
        rx = ibv_reg_mr(resources.verbs_pd, buf->rx, width,
                        IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        check(tx && rx, "DOCA payload registration failed");
        std::cout << reinterpret_cast<uintptr_t>(buf->rx) << ' ' << rx->rkey << std::endl;
        Word key{};
        check(bool(std::cin >> queue.remote >> key) && queue.remote && !(queue.remote % width),
              "invalid DOCA remote inbox");
        queue.local_key = htonl(tx->lkey);
        queue.remote_key = htonl(key);
    }
};
} // namespace
