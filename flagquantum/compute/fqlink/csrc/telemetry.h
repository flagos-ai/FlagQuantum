// Included inside rdma.cu. Keep I/O and allocation outside the timed loop.
#pragma once

struct SpikeTrace {
    struct Event {
        Word sequence;
        long long start, posted, received;
        int cpu_before, cpu_after;
        long voluntary, involuntary;
        long long gap_ns;
    };
    static constexpr size_t limit = 4096;
    std::vector<Event> events;
    rusage previous{};
    Word missed{};

    static rusage usage() {
        rusage value{};
        check(!getrusage(RUSAGE_THREAD, &value), "thread counters unavailable");
        return value;
    }

    SpikeTrace() {
        events.reserve(limit);
        previous = usage();
    }

    static long long ns(Clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
    }

    void record(Word i, Clock::time_point start, Clock::time_point posted,
                Clock::time_point received, int cpu, Clock::duration gap) {
        ++missed;
        if (events.size() >= limit) return;
        int after = sched_getcpu();
        auto current = usage();
        events.push_back({i, ns(start), ns(posted), ns(received), cpu, after,
                          current.ru_nvcsw - previous.ru_nvcsw,
                          current.ru_nivcsw - previous.ru_nivcsw,
                          std::chrono::duration_cast<std::chrono::nanoseconds>(gap).count()});
        previous = current;
    }

    void report() const {
        std::cout << "trace " << events.size() << ' ' << missed - events.size() << '\n';
        for (auto &e : events)
            std::cout << e.sequence << ' ' << e.start << ' ' << e.posted << ' '
                      << e.received << ' ' << e.cpu_before << ' ' << e.cpu_after
                      << ' ' << e.voluntary << ' ' << e.involuntary << ' ' << e.gap_ns << '\n';
    }
};
