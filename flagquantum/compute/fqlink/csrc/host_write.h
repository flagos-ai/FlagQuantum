// Included in rdma.cu after Endpoint. One inline RC write in each direction.
// Only the aligned receive slot is exposed to the trusted remote peer.
#pragma once

void host_write(Endpoint &ep, bool client, Word count, bool rpc) {
    constexpr Word interval = 16;
    const Word total = warmup + count;
    ep.inbox = ibv_reg_mr(ep.pd, ep.raw_rx, width, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    check(ep.inbox, "cannot register host write inbox");
    std::cout << reinterpret_cast<uintptr_t>(ep.raw_rx) << ' ' << ep.inbox->rkey << std::endl;
    Word tx[width / sizeof(Word)]{};
    ibv_sge sge{reinterpret_cast<uintptr_t>(tx), width, 0};
    ibv_send_wr wr{}, *bad{};
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_RDMA_WRITE;
    auto &target = wr.wr.rdma;
    check(bool(std::cin >> target.remote_addr >> target.rkey) && target.remote_addr &&
          !(target.remote_addr % width), "invalid host inbox");
    std::vector<long long> times;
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

    start_barrier();
    for (Word i = 0; i < total; ++i) {
        const Word tag = ((i % 65535) + 1) << 16;
        Clock::time_point start{};
        if (client) {
            process(&ep.host, Step::prepare, i, ep.table);
            for (Word j = 0; j < width / 4; ++j)
                tx[j] = tag | Word(ep.host.tx[2*j]) | (Word(ep.host.tx[2*j+1]) << 8);
            start = Clock::now();
            send(i);
        }
        // Check each word of one snapshot. Never use a separate ready flag
        // or assume that the NIC publishes a whole cache line atomically.
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        Word snapshot[width / 4];
        for (;;) {
            Word mismatch = 0;
            for (Word j = 0; j < width / 4; ++j) {
                snapshot[j] = __atomic_load_n(ep.raw_rx + j, __ATOMIC_RELAXED);
                mismatch |= (snapshot[j] ^ tag) & 0xffff0000u;
            }
            if (!mismatch) break;
            check(Clock::now() < deadline, "host write arrival timeout");
        }
        ++arrivals;
        if (client) {
            const auto end = Clock::now();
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
            if (i >= warmup)
                times.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count());
        } else {
            std::memcpy(tx, snapshot, width);
            send(i);
        }
    }
    check(arrivals == total && sends == (total + interval - 1) / interval, "incomplete host writes");
    std::cout << "ok host " << count << (rpc ? " host_rpc " : " host_write ")
              << sends << " 0 " << arrivals << std::endl;
    for (auto ns : times) std::cout << ns << '\n';
}
