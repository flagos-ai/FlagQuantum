// Included inside selection.cuh. Only the owner thread touches the control
// stream. Worker futures finish before any candidate resources can unwind.
#pragma once

struct ConnectionPool {
    const int size;
    const bool client, parallel;
    std::unique_ptr<Candidate[]> entries;
    long long create_ns{}, connect_ns{};

    template<class F>
    void each(F fn) {
        if (!parallel || size == 1) {
            for (int k = 0; k < size; ++k) fn(entries[k]);
            return;
        }
        std::vector<std::future<void>> workers;
        for (int k = 0; k < size; ++k)
            workers.push_back(std::async(std::launch::async, [&, k] {
                if (!client) gpu(cudaSetDevice(0));
                fn(entries[k]);
            }));
        for (auto &worker : workers) worker.get();
    }

    ConnectionPool(const char *nic, int index, Table table, bool host, int n, bool concurrent)
        : size(n), client(host), parallel(concurrent), entries(std::make_unique<Candidate[]>(n)) {
        auto start = Clock::now();
        each([&](Candidate &c) { c.open(nic, table, client); });
        create_ns = elapsed_ns(Clock::now(), start);
        for (int k = 0; k < size; ++k) entries[k].announce(index, client);
        for (int k = 0; k < size; ++k) entries[k].receive(index, client);
        start = Clock::now();
        each([&](Candidate &c) {
            if (client) c.ep.connect(index, true, &c.peer);
            else c.queues.connect(c.ep, index, &c.peer);
        });
        connect_ns = elapsed_ns(Clock::now(), start);
    }

    // A task boundary retires a whole signal interval. This keeps the SQ
    // producer and the collapsed completion counter continuous across tasks.
    void serve(int best, Word probed, Word first) {
        std::vector<Word> offsets(size, probed);
        offsets[best] = first;
        Word id = entries[best].number(client);
        std::cout << "pool " << best << ' ' << id << ' ' << first << ' '
                  << create_ns << ' ' << connect_ns << std::endl;
        std::string command;
        while (std::cin >> command) {
            if (command == "close") return;
            int cpu = -1;
            const bool trial = command == "cpu";
            if (trial)
                check(client && bool(std::cin >> cpu >> command), "invalid CPU trial");
            Word count{}, tracing{}, delay{};
            const bool hint = command == "hint";
            if (hint || command == "route") {
                Word expected{};
                check(bool(std::cin >> best >> expected >> tracing >> delay) &&
                      best >= 0 && best < size && offsets[best] == expected &&
                      tracing <= 1 && delay <= 100, "invalid pool route");
            } else check(command == "run", "invalid pool command");
            auto &c = entries[best];
            first = offsets[best];
            check(bool(std::cin >> count) && count >= 16 &&
                  count <= 10000000 && count % signal_interval == 0 &&
                  first <= 0x7fffffffu - warmup - count, "invalid pool task");
            std::unique_ptr<SpikeTrace> trace;
            if (client && tracing) trace = std::make_unique<SpikeTrace>();
            std::unique_ptr<CpuTrial> placement;
            if (trial) placement = std::make_unique<CpuTrial>(cpu);
            const auto start = Clock::now();
            if (client) {
                auto run = write_rounds(c.ep, true, count, true, c.address, c.key, first,
                                        trace.get(), delay, hint);
                if (placement) placement->finish();
                std::cout << "elapsed " << elapsed_ns(run.measured, start) << ' '
                          << elapsed_ns(run.done, run.measured) << '\n';
                report_latency(run.times);
                if (placement) placement->report();
                if (trace) trace->report();
            } else {
                run_device(c.ep.buf, c.ep.table, c.q, false, count, "bf_rpc", first, false, tracing != 0);
            }
            first += count + warmup;
            offsets[best] = first;
            std::cout << "done " << best << ' ' << c.number(client) << ' ' << first << std::endl;
        }
    }
};
