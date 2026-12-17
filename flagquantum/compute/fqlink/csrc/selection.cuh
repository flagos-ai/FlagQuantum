// Optional host-to-GPU selection. Each candidate owns a separate inbox,
// send queue and completion queue for its entire lifetime.
#pragma once

namespace {
struct Candidate {
    Endpoint ep;
    VramQueues queues;
    Mappings maps;
    DeviceQueue q{};
    uintptr_t address{};
    Word key{};
    long long median{}, tail{}, sum{};

    ibv_qp_attr peer{};

    void open(const char *nic, Table table, bool client) {
        ep.table = table;
        ep.open(nic, !client, !client, client);
        void *rx = client ? static_cast<void *>(ep.raw_rx) : static_cast<void *>(ep.buf->rx);
        ep.inbox = ibv_reg_mr(ep.pd, rx, width, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        check(ep.inbox, "candidate inbox registration failed");
        if (!client) {
            maps.validate();
            require_gpu_scope(ep, "bf_rpc");
            q = queues.create(ep, maps, true, true);
            q.submission = Submission::early_gpu;
        }
    }

    Word number(bool client) const { return client ? ep.qp->qp_num : queues.number; }

    void announce(int index, bool client) {
        Endpoint::announce(ep.context, index, number(client));
        ep.announced = true;
        std::cout << reinterpret_cast<uintptr_t>(ep.inbox->addr) << ' ' << ep.inbox->rkey << std::endl;
    }

    void receive(int index, bool client) {
        peer = ep.exchange(index, number(client));
        check(bool(std::cin >> address >> key) && address && !(address % width),
              "invalid candidate inbox");
        q.remote = address;
        q.rkey = key;
    }

    void probe(Word samples) {
        auto result = write_rounds(ep, true, samples, true, address, key);
        auto &rtt = result.times;
        std::sort(rtt.begin(), rtt.end());
        median = rtt[(samples - 1) / 2];
        tail = rtt[(99 * samples - 1) / 100];
        for (auto ns : rtt) sum += ns;
    }
};

// The first warm-up on the winning QP announces the choice in-band. No
// additional SSH barrier, duplicate RPC or new connection is needed.
// The client cannot advance until this request receives a reply. The GPU
// still validates every tag before dispatching the full frame.
int await_winner(Candidate *pool, int size, Word first) {
    auto deadline = Clock::now() + std::chrono::seconds(5);
    while (Clock::now() < deadline) {
        for (int k = 0; k < size; ++k) {
            Word value{};
            gpu(cudaMemcpy(&value, pool[k].ep.buf->rx, sizeof(value), cudaMemcpyDeviceToHost));
            if ((value >> 16) == first + 1) return k;
        }
    }
    throw std::runtime_error("candidate selection timeout");
}

long long elapsed_ns(Clock::time_point end, Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

#include "connection_pool.cuh"

void select_qp(const char *nic, int index, Table table, bool client, Word count,
               int size, int probes, Clock::time_point entered, const std::string &mode) {
    check(size >= 1 && size <= 8 && probes >= 16 && probes <= 4096 && probes % 16 == 0,
          "invalid candidate or probe count");
    ConnectionPool connections(nic, index, table, client, size, mode == "parallel");
    Candidate *pool = connections.entries.get();
    start_barrier();
    const auto ready = Clock::now();
    const Word first = size == 1 ? 0 : warmup + probes;
    int best = 0;
    if (size > 1) {
        for (int k = 0; k < size; ++k) {
            auto &c = pool[k];
            if (client) {
                c.probe(probes);
                const auto &b = pool[best];
                if (c.median < b.median || (c.median == b.median && c.tail < b.tail))
                    best = k;
            } else {
                run_device(c.ep.buf, table, c.q, false, probes, "bf_rpc", 0, true);
            }
        }
        if (!client) best = await_winner(pool, size, first);
    }
    auto &winner = pool[best];
    if (!client) {
        std::cout << "selected " << best << std::endl;
        run_device(winner.ep.buf, table, winner.q, false, count, "bf_rpc", first);
        if (mode != "once") connections.serve(best, first, first + warmup + count);
        return;
    }
    const auto selected = size > 1 ? Clock::now() : ready;
    auto run = write_rounds(winner.ep, true, count, true, winner.address, winner.key, first);
    std::cout << "selected " << best << ' ' << elapsed_ns(ready, entered)
              << ' ' << elapsed_ns(selected, ready) << ' ' << elapsed_ns(run.measured, selected)
              << ' ' << elapsed_ns(run.first_done, entered) << ' ' << elapsed_ns(run.done, entered)
              << std::endl;
    if (size > 1)
        for (int k = 0; k < size; ++k)
            std::cout << pool[k].median << ' ' << pool[k].tail << ' ' << pool[k].sum << '\n';
    print_host(run, count, true);
    if (mode != "once") connections.serve(best, first, first + warmup + count);
}
} // namespace
