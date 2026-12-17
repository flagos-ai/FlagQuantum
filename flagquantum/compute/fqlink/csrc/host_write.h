// Included in rdma.cu after Endpoint. One inline RC write in each direction.
// Only the aligned receive slot is exposed to the trusted remote peer.
#pragma once

struct HostRun {
    std::vector<long long> times;
    Clock::time_point measured{}, first_done{}, done{};
};

HostRun write_rounds(Endpoint &ep, bool client, Word count, bool rpc,
                     uintptr_t address, Word key, Word first = 0,
                     SpikeTrace *trace = nullptr, Word test_delay_us = 0,
                     bool hint_poll = false) {
    constexpr Word interval = 16;
    const Word total = first + warmup + count;
    HostRun run;
    Word tx[width / sizeof(Word)]{};
    ibv_sge sge{reinterpret_cast<uintptr_t>(tx), width, 0};
    ibv_send_wr wr{}, *bad{};
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    auto &target = wr.wr.rdma;
    target.remote_addr = address;
    target.rkey = key;
    auto &times = run.times;
    if (client) times.reserve(count);
    Word sends = 0, arrivals = 0;
    auto send = [&](Word i) {
        const bool signal = (i + 1) % interval == 0 || i + 1 == total;
        wr.wr_id = i + 1;
        wr.send_flags = IBV_SEND_INLINE | (signal ? IBV_SEND_SIGNALED : 0);
        check(!ibv_post_send(ep.qp, &wr, &bad), "inline write failed");
        if (!signal) return;
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        ibv_wc wc{};
        for (;;) {
            int n = ibv_poll_cq(ep.cq, 1, &wc);
            check(n >= 0, "write CQ poll failed");
            if (n) break;
            check(Clock::now() < deadline, "write completion timeout");
        }
        check(wc.status == IBV_WC_SUCCESS && wc.opcode == IBV_WC_RDMA_WRITE &&
              wc.wr_id == wr.wr_id, "invalid write completion");
        ++sends;
    };

    for (Word i = first; i < total; ++i) {
        if (i == first + warmup) run.measured = Clock::now();
        const Word tag = ((i % 65535) + 1) << 16;
        Clock::time_point start{}, posted{};
        int cpu = -1;
        if (client) {
            process(&ep.host, Step::prepare, i, ep.table);
            for (Word j = 0; j < width / 4; ++j)
                tx[j] = tag | Word(ep.host.tx[2*j]) | (Word(ep.host.tx[2*j+1]) << 8);
            if (trace) cpu = sched_getcpu();
            start = Clock::now();
            send(i);
            if (trace) posted = Clock::now();
            if (test_delay_us && i >= first + warmup) {
                const auto until = start + std::chrono::microseconds(test_delay_us);
                while (Clock::now() < until) {}
            }
        }
        // Check each word of one snapshot. Never use a separate ready flag
        // or assume that the NIC publishes a whole cache line atomically.
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        Word snapshot[width / 4];
        auto previous = posted;
        Clock::duration gap{};
        auto checkpoint = [&] {
            const auto now = Clock::now();
            if (trace) {
                gap = std::max(gap, now - previous);
                previous = now;
            }
            check(now < deadline, "host write arrival timeout");
        };
        for (;;) {
            if (hint_poll) {
                // A matching first word only hints that a full scan may succeed.
                // Bound clock amortization even if the peer never writes.
                Word spins = 0;
                while ((__atomic_load_n(&ep.raw_rx[0], __ATOMIC_RELAXED) >> 16) != (tag >> 16)) {
                    if (++spins == 64) {
                        checkpoint();
                        spins = 0;
                    }
                }
            }
            Word mismatch = 0;
            for (Word j = 0; j < width / 4; ++j) {
                snapshot[j] = __atomic_load_n(ep.raw_rx + j, __ATOMIC_RELAXED);
                mismatch |= (snapshot[j] ^ tag) & 0xffff0000u;
            }
            if (!mismatch) break;
            checkpoint();
        }
        ++arrivals;
        if (client) {
            const auto end = Clock::now();
            if (trace && i >= first + warmup && end - start > std::chrono::microseconds(10))
                trace->record(i, start, posted, end, cpu, std::max(gap, end - previous));
            if (rpc) {
                // Decode the validated snapshot after the same stop timestamp
                // as host loopback. Never reload a mutable inbox for verification.
                for (Word j = 0; j < width / 4; ++j) {
                    ep.host.rx[2*j] = Byte(snapshot[j]);
                    ep.host.rx[2*j+1] = Byte(snapshot[j] >> 8);
                }
                process(&ep.host, Step::verify, i, ep.table);
                check(!ep.host.errors, "incorrect GPU RPC reply");
            } else check(!std::memcmp(tx, snapshot, width), "incorrect write reply");
            if (i == first + warmup) run.first_done = Clock::now();
            if (i >= first + warmup)
                times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
        } else {
            std::memcpy(tx, snapshot, width);
            send(i);
        }
    }
    run.done = Clock::now();
    check(arrivals == count + warmup && sends == (arrivals + interval - 1) / interval,
          "incomplete host writes");
    return run;
}

void print_host(const HostRun &run, Word count, bool rpc) {
    const Word arrivals = count + warmup;
    const Word sends = (arrivals + 15) / 16;
    std::cout << "ok host " << count << (rpc ? " host_rpc " : " host_write ")
              << sends << " 0 " << arrivals << std::endl;
    for (auto ns : run.times) std::cout << ns << '\n';
}

void host_write(Endpoint &ep, bool client, Word count, bool rpc) {
    ep.inbox = ibv_reg_mr(ep.pd, ep.raw_rx, width, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    check(ep.inbox, "cannot register host write inbox");
    std::cout << reinterpret_cast<uintptr_t>(ep.raw_rx) << ' ' << ep.inbox->rkey << std::endl;
    uintptr_t address{};
    Word key{};
    check(bool(std::cin >> address >> key) && address && !(address % width), "invalid host inbox");
    start_barrier();
    print_host(write_rounds(ep, client, count, rpc, address, key), count, rpc);
}
