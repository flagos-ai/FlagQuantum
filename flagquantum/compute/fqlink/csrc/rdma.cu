// One outstanding RPC or tagged loopback on a RoCE reliable connection.
// Only explicit write benchmarks share a remote key for its RX slot.
#include "dispatch.h"
#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#ifdef FQLINK_MLX5
#include <infiniband/mlx5dv.h>
#endif
#include <type_traits>
#include <chrono>
#include <sched.h>
#include <sys/resource.h>
#include <algorithm>
#include <memory>
#include <future>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fqlink;
using Clock = std::chrono::steady_clock;
namespace {
constexpr Word width = 64, warmup = 64;
constexpr Word uc_capacity = 256;
struct Buffers {
    Byte tx[width], rx[width];
    Word errors;
};
enum class Step { prepare, respond, verify };

FQ_DEVICE void process(Buffers *b, Step step, Word i, Table table,
                       const Byte *decoded = nullptr) {
    Byte *tx = b->tx;
    const Byte *rx = decoded ? decoded : b->rx;
    if (step == Step::prepare) {
        store(tx, request);
        store(tx + 4, (i & 1) ? table.vote_id : table.echo_id);
        store(tx + 8, 1);
        store(tx + 12, i);
        store(tx + 16, ~i);
        store(tx + 20, 0x01020304);
        tx[header] = Byte((i / 2) & 31);
    } else if (step == Step::respond) {
        if (!dispatch(rx, tx, width, table))
            ++b->errors;
    } else {
        unsigned value = (i / 2) & 31;
        if (i & 1) {
            unsigned ones = 0;
            for (unsigned v = value; v; v &= v - 1) ++ones;
            value = ones >= 3;
        }
        if (load(rx) != response || load(rx + 4) != 0 || load(rx + 8) != 1 ||
            load(rx + 12) != i || load(rx + 16) != ~i ||
            load(rx + 20) != 0x01020304 || rx[header] != value)
            ++b->errors;
    }
}

__global__ void execute(Buffers *b, Step step, Word i, Table table) {
    process(b, step, i, table);
}

void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
void gpu(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

struct Endpoint {
    ibv_context *context{};
    ibv_pd *pd{};
    ibv_cq *cq{};
    ibv_qp *qp{};
    ibv_mr *mr{};
    ibv_mr *inbox{}, *stage_mr{};
    Word *staging{};
    alignas(64) Word raw_rx[width / sizeof(Word)]{};
    Buffers host{};
    Buffers *buf = &host;
    Table table{};

    ~Endpoint() {
        if (qp) ibv_destroy_qp(qp);
        if (cq) ibv_destroy_cq(cq);
        if (stage_mr) ibv_dereg_mr(stage_mr);
        if (staging) cudaFree(staging);
        if (inbox) ibv_dereg_mr(inbox);
        if (mr) ibv_dereg_mr(mr);
        if (buf != &host) cudaFree(buf);
        if (pd) ibv_dealloc_pd(pd);
        if (context) ibv_close_device(context);
    }

    void open(const char *device, bool direct, bool vram, bool raw, bool uc = false) {
        const size_t bytes = sizeof(Buffers) * (uc ? uc_capacity : 1);
        int n = 0;
        auto devices = ibv_get_device_list(&n);
        check(devices, "cannot list verbs devices");
        for (int i = 0; i < n; ++i)
            if (std::strcmp(ibv_get_device_name(devices[i]), device) == 0)
            {
#ifdef FQLINK_MLX5
                if (vram) {
                    mlx5dv_context_attr attr{};
                    attr.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
                    context = mlx5dv_open_device(devices[i], &attr);
                    break;
                }
#endif
                context = ibv_open_device(devices[i]);
                break;
            }
        ibv_free_device_list(devices);
        check(context, "cannot open requested verbs device");
        pd = ibv_alloc_pd(context);
        check(pd, "cannot allocate protection domain");
        if (direct) {
            gpu(cudaSetDevice(0));
            Buffers *ptr = nullptr;
            gpu(cudaMalloc(&ptr, bytes));
            buf = ptr;
            unsigned one = 1;
            check(cuPointerSetAttribute(&one, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
                  reinterpret_cast<CUdeviceptr>(buf)) == CUDA_SUCCESS, "SYNC_MEMOPS failed");
            gpu(cudaMemset(buf, 0, bytes));
            gpu(cudaDeviceSynchronize());
        }
        mr = ibv_reg_mr(pd, buf, bytes, IBV_ACCESS_LOCAL_WRITE);
        check(mr, direct ? "GPU MR registration failed; check peer memory support"
                         : "host MR registration failed");
        if (vram) return;
        cq = ibv_create_cq(context, uc ? uc_capacity : 8, nullptr, nullptr, 0);
        check(cq, "cannot create completion queue");
        ibv_qp_init_attr init{};
        init.send_cq = init.recv_cq = cq;
        init.qp_type = uc ? IBV_QPT_UC : IBV_QPT_RC;
        init.cap.max_send_wr = 2;
        init.cap.max_recv_wr = uc ? uc_capacity : 2;
        init.cap.max_send_sge = init.cap.max_recv_sge = 1;
        if (raw) {
            init.cap.max_send_wr = 16;
            init.cap.max_inline_data = width;
        }
        qp = ibv_create_qp(pd, &init);
        check(qp, uc ? "cannot create UC queue pair" : "cannot create RC queue pair");
    }

    static void announce(ibv_context *context, int index, Word number) {
        ibv_gid_entry gid{};
        char address[INET6_ADDRSTRLEN]{};
        check(!ibv_query_gid_ex(context, 1, index, &gid, 0) &&
              gid.gid_type == IBV_GID_TYPE_ROCE_V2 &&
              inet_ntop(AF_INET6, gid.gid.raw, address, sizeof(address)), "expected RoCE v2 GID");
        std::cout << address << ' ' << number << std::endl;
    }

    bool announced = false;
    static ibv_qp_attr exchange_on(ibv_context *context, int index, Word number, bool sent = false) {
        if (!sent) announce(context, index, number);
        ibv_qp_attr a{};
        std::string peer;
        std::cin >> peer >> a.dest_qp_num;
        a.qp_state = IBV_QPS_RTR;
        a.path_mtu = IBV_MTU_256;
        a.min_rnr_timer = 12;
        a.ah_attr.is_global = 1;
        a.ah_attr.port_num = 1;
        a.ah_attr.grh.sgid_index = index;
        a.ah_attr.grh.hop_limit = 32;
        check(std::cin.good() && a.dest_qp_num && a.dest_qp_num <= 0xffffff &&
              inet_pton(AF_INET6, peer.c_str(), a.ah_attr.grh.dgid.raw) == 1,
              "invalid peer endpoint");
        return a;
    }

    ibv_qp_attr exchange(int index, Word number) {
        return exchange_on(context, index, number, announced);
    }

    void connect(int index, bool raw, const ibv_qp_attr *peer = nullptr) {
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_INIT;
        if (raw) a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        a.port_num = 1;
        check(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX |
              IBV_QP_PORT | IBV_QP_ACCESS_FLAGS), "QP INIT failed");
        a = peer ? *peer : exchange(index, qp->qp_num);
        const bool uc = qp->qp_type == IBV_QPT_UC;
        const int rc_rtr = IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        const int rc_rts = IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_MAX_QP_RD_ATOMIC;
        check(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
              IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | (uc ? 0 : rc_rtr)), "QP RTR failed; check RoCE routing");
        a.qp_state = IBV_QPS_RTS;
        a.timeout = 14;
        a.retry_cnt = a.rnr_retry = 5;
        check(!ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_SQ_PSN |
              (uc ? 0 : rc_rts)), "QP RTS failed");
    }

    void receive() {
        ibv_sge s{reinterpret_cast<uintptr_t>(buf->rx), width, mr->lkey};
        ibv_recv_wr wr{}, *bad{};
        wr.wr_id = 1;
        wr.sg_list = &s;
        wr.num_sge = 1;
        check(!ibv_post_recv(qp, &wr, &bad), "post receive failed");
    }
    void send() {
        ibv_sge s{reinterpret_cast<uintptr_t>(buf->tx), width, mr->lkey};
        ibv_send_wr wr{}, *bad{};
        wr.wr_id = 2;
        wr.opcode = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.sg_list = &s;
        wr.num_sge = 1;
        check(!ibv_post_send(qp, &wr, &bad), "post send failed");
    }
    void wait(unsigned pending) {
        auto deadline = Clock::now() + std::chrono::seconds(5);
        while (pending) {
            ibv_wc wc{};
            int count = ibv_poll_cq(cq, 1, &wc);
            check(count >= 0, "CQ poll failed");
            if (!count) {
                check(Clock::now() < deadline, "completion timeout");
                continue;
            }
            check(wc.status == IBV_WC_SUCCESS, ibv_wc_status_str(wc.status));
            check((pending & wc.wr_id) && ((wc.wr_id == 1 && wc.opcode == IBV_WC_RECV &&
                  wc.byte_len == width) || (wc.wr_id == 2 && wc.opcode == IBV_WC_SEND)),
                  "unexpected completion");
            pending &= ~wc.wr_id;
        }
    }
    void compute(Step step, Word i) {
        if (buf == &host) {
            process(buf, step, i, table);
        } else {
            // CUDA work is submitted after RX completion. Synchronize before
            // posting TX or reusing the buffer. No payload copy on the host.
            execute<<<1,1>>>(buf, step, i, table);
            gpu(cudaGetLastError());
            gpu(cudaDeviceSynchronize());
        }
    }
};
} // namespace

static bool blueflame(const std::string &bench) {
    return bench == "bf_loopback" || bench == "bf_rpc" || bench == "bf_profile";
}

static bool gpu_scope_rpc(const std::string &bench) {
    return bench == "gpu_fence_rpc" || bench == "packed_rpc" || blueflame(bench);
}

static bool collapsed_rpc(const std::string &bench) {
    return bench == "collapsed_rpc" || bench == "early_rpc" || gpu_scope_rpc(bench);
}

static bool polling_rpc(const std::string &bench) {
    return bench == "poll_rpc" || collapsed_rpc(bench);
}

#ifdef FQLINK_MLX5
template<class T>
void report_latency(std::vector<T> &times) {
    constexpr size_t window = 100000;
    auto emit = [&](size_t begin, size_t n) {
        auto data = times.data() + begin;
        std::sort(data, data + n);
        auto quantile = [&](size_t rank) { return data[(n * rank - 1) / 10000]; };
        const auto late = data + n - std::upper_bound(data, data + n, T(10000));
        std::cout << n << ' ' << quantile(5000) << ' ' << quantile(9900) << ' '
                  << quantile(9990) << ' ' << quantile(9999) << ' ' << data[n-1]
                  << ' ' << late << ' ' << (data + n - std::upper_bound(data, data + n, T(50000)))
                  << '\n';
    };
    // Sort only after the final checked reply. Window boundaries keep
    // their original order until all per-window statistics are emitted.
    for (size_t i = 0; i < times.size(); i += window)
        emit(i, std::min(window, times.size() - i));
    emit(0, times.size());
}

#include "mlx5_device.cuh"
#include "mlx5_vram.cuh"
#endif

static void start_barrier() {
    std::cout << "ready" << std::endl;
    std::string go;
    check(bool(std::cin >> go) && go == "go", "missing start barrier");
}

#include "telemetry.h"
#include "host_write.h"
#ifdef FQLINK_MLX5
static void require_gpu_scope(Endpoint &ep, const std::string &bench) {
    cudaDeviceProp props{};
    ibv_device_attr nic{};
    gpu(cudaGetDeviceProperties(&props, 0));
    check(props.major == 9 && props.minor == 0 &&
          !ibv_query_device(ep.context, &nic) && nic.vendor_id == 0x02c9 &&
          nic.vendor_part_id == 4129, "GPU fence experiment requires SM90 and ConnectX-7");
    if (blueflame(bench)) {
        cudaFuncAttributes attr{};
        gpu(cudaFuncGetAttributes(&attr, batched_rpc<false, true, true, true, false, false, DeviceQueue>));
        check(CUDA_VERSION >= 12000 && attr.binaryVersion >= 90 && attr.ptxVersion >= 90,
              "BlueFlame requires a CUDA 12+ SM90 build");
    }
}
#include "selection.cuh"
#include "endpoint.cuh"
#endif

int main(int argc, char **argv) try {
#ifdef FQLINK_MLX5
    if (argc == 2 && std::string(argv[1]) == "pcie") {
        probe_reads();
        return 0;
    }
#endif
    const auto entered = Clock::now();
    if (argc != 8 && argc != 9 && argc != 11 && argc != 12) return 2;
    const std::string bench = argc >= 9 ? argv[8] : "rpc";
    const std::string role(argv[1]), memory(argv[2]);
    const int index = std::stoi(argv[4]), count = std::stoi(argv[5]);
    bool device = false, vram = false;
#ifdef FQLINK_MLX5
    vram = memory == "vram";
    device = vram || memory == "device";
    if (device) gpu(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
#endif
#ifdef FQLINK_MLX5
    if (argc == 9 && (bench == "endpoint" || bench == "endpoint_uc")) {
        check(memory == "device" && index >= 0 && index <= 255 && count == 1,
              "bad endpoint parameters");
        endpoint_session(argv[3], index, {Word(std::stoul(argv[6])), Word(std::stoul(argv[7])), 3},
                         role, bench == "endpoint_uc");
        return 0;
    }
#endif
    check((role == "client" || role == "server") && (memory == "host" || memory == "gpu" || device)
          && index >= 0 && index <= 255 && count >= 1 && count <=
          ((argc == 9 && vram && bench == "bf_rpc") ? 10000000 : 100000), "bad arguments");
    Endpoint ep;
    ep.table = {Word(std::stoul(argv[6])), Word(std::stoul(argv[7])), 3};
    if (argc >= 11) {
#ifdef FQLINK_MLX5
        bool client = role == "client";
        check(client ? memory == "host" && bench == "host_rpc" : vram && bench == "bf_rpc",
              "selection requires a host RPC client and BlueFlame server");
        const std::string mode = argc == 12 ? argv[11] : "once";
        check(mode == "once" || ((mode == "serial" || mode == "parallel") && count == 16),
              "invalid pool mode");
        select_qp(argv[3], index, ep.table, client, count, std::stoi(argv[9]),
                  std::stoi(argv[10]), entered, mode);
        return 0;
#else
        throw std::runtime_error("selection requires an mlx5 build");
#endif
    }
#if defined(FQLINK_MLX5) && defined(FQLINK_DOCA)
    if (vram && bench == "doca_rpc") {
        Mappings{}.validate();
        DocaPeer peer;
        peer.open(argv[3], index, role == "client", count);
        start_barrier();
        run_device(peer.buf, ep.table, peer.queue, role == "client", count, bench);
        return 0;
    }
#endif
    const bool staged = bench == "staged_rpc";
    const bool poll = staged || polling_rpc(bench);
    const bool fast = poll || bench == "inline_rpc" || bench == "write_rpc";
    const bool host_rpc = role == "client" && bench == "host_rpc";
    const bool raw = memory == "host" && (bench == "host_write" || host_rpc);
    check(raw || bench == "rpc" || (vram && (fast || bench == "loopback" || bench == "write" ||
          bench == "breakdown" || bench == "doorbell")), "unsupported benchmark");
    ep.open(argv[3], memory != "host", vram, raw);
    if (!vram) ep.connect(index, raw);
    if (raw) {
        host_write(ep, role == "client", count, host_rpc);
        return 0;
    }
#ifdef FQLINK_MLX5
    VramQueues queues;
    Mappings maps;
    DeviceQueue queue{};
    if (device) {
        maps.validate();
        if (vram) {
            if (poll || bench == "write" || bench == "write_rpc") {
                ep.inbox = ibv_reg_mr(ep.pd, ep.buf->rx, width,
                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
                check(ep.inbox, "cannot register write inbox");
            }
            if (staged) {
                gpu(cudaMalloc(&ep.staging, signal_interval * width));
                ep.stage_mr = ibv_reg_mr(ep.pd, ep.staging, signal_interval * width,
                                         IBV_ACCESS_LOCAL_WRITE);
                check(ep.stage_mr, "cannot register staged TX slots");
            }
            if (gpu_scope_rpc(bench)) require_gpu_scope(ep, bench);
            queue = queues.create(ep, maps, collapsed_rpc(bench), blueflame(bench));
            if (gpu_scope_rpc(bench)) queue.submission = Submission::early_gpu;
            if (bench == "early_rpc") queue.submission = Submission::early_system;
            if (bench == "collapsed_rpc") queue.submission = Submission::collapsed;
            queues.connect(ep, index);
            if (ep.inbox) {
                std::cout << reinterpret_cast<uintptr_t>(ep.buf->rx) << ' '
                          << ep.inbox->rkey << std::endl;
                check(bool(std::cin >> queue.remote >> queue.rkey) && queue.remote &&
                      !(queue.remote % width), "invalid remote inbox");
            }
        } else {
            queue = maps.bind(ep);
        }
        if (fast) {
            check(queue.sq_count >= 2 * signal_interval && queue.sq_count % 2 == 0 &&
                  queue.rq_count == 16 && queue.cq_count >= 64 && !queue.bf_size,
                  "unsupported inline queue geometry");
            if (!poll) prime_ring<<<1, 1>>>(queue, ep.buf);
            gpu(cudaGetLastError());
            gpu(cudaDeviceSynchronize());
        } else if (role == "server" && !ep.inbox) {
            prime<<<1, 1>>>(queue, ep.buf);
            gpu(cudaGetLastError());
            gpu(cudaDeviceSynchronize());
        }
    }
#endif
    if (!device && role == "server") ep.receive();
    start_barrier();
#ifdef FQLINK_MLX5
    if (device) {
        if (staged) {
            queue.key = ep.stage_mr->lkey;
            run_device(ep.buf, ep.table, StagedQueue{queue, ep.staging},
                       role == "client", count, bench);
        } else {
            run_device(ep.buf, ep.table, queue, role == "client", count, bench);
        }
        return 0;
    }
#endif
    std::vector<long long> times;
    times.reserve(count);
    for (Word i = 0; i < warmup + count; ++i) {
        if (role == "client") {
            ep.compute(Step::prepare, i);
            ep.receive();
            auto start = Clock::now();
            ep.send();
            ep.wait(3);
            auto end = Clock::now();
            ep.compute(Step::verify, i);
            if (i >= warmup)
                times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
        } else {
            // Post the next receive before replying. Its completion can
            // overtake our send completion, so drain both in either order.
            ep.wait(i ? 3 : 1);
            ep.compute(Step::respond, i);
            if (i + 1 < warmup + count) ep.receive();
            ep.send();
            if (i + 1 == warmup + count) ep.wait(2);
        }
    }
    Word errors = ep.host.errors;
    if (memory == "gpu")
        gpu(cudaMemcpy(&errors, &ep.buf->errors, sizeof(errors), cudaMemcpyDeviceToHost));
    check(errors == 0, "RPC validation failed");
    std::cout << "ok " << (ep.buf == &ep.host ? "host" : "gpu") << ' ' << count << std::endl;
    for (auto ns : times) std::cout << ns << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 1;
}
