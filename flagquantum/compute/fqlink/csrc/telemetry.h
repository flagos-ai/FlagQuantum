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

// Limit the session owner to a subset of its launch mask for one task.
// Native failures terminate the peer. A successful task restores the mask
// before publishing results or accepting the next command.
struct CpuTrial {
    cpu_set_t original{};
    int requested{}, start_cpu{}, end_cpu{};
    rusage before{}, after{};
    Clock::time_point started{};
    long long wall_ns{}, active_ns{};

    static long long thread_ns() {
        timespec value{};
        check(!clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value), "thread clock unavailable");
        return value.tv_sec * 1000000000LL + value.tv_nsec;
    }

    explicit CpuTrial(int cpu) : requested(cpu) {
        check(!sched_getaffinity(0, sizeof(original), &original), "cannot read CPU mask");
        if (cpu != -1) {
            check(cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &original),
                  "CPU outside launch mask");
            cpu_set_t target{};
            CPU_ZERO(&target);
            CPU_SET(cpu, &target);
            check(!sched_setaffinity(0, sizeof(target), &target), "cannot pin client");
        }
        start_cpu = sched_getcpu();
        before = SpikeTrace::usage();
        started = Clock::now();
        active_ns = thread_ns();
    }

    void finish() {
        active_ns = thread_ns() - active_ns;
        wall_ns = SpikeTrace::ns(Clock::now()) - SpikeTrace::ns(started);
        after = SpikeTrace::usage();
        end_cpu = sched_getcpu();
        if (requested != -1)
            check(!sched_setaffinity(0, sizeof(original), &original), "cannot restore CPU mask");
        cpu_set_t current{};
        check(!sched_getaffinity(0, sizeof(current), &current) && CPU_EQUAL(&current, &original),
              "client CPU mask changed");
    }

    void report() const {
        std::cout << "cpu " << requested << ' ' << start_cpu << ' ' << end_cpu << ' '
                  << wall_ns << ' ' << active_ns << ' ' << after.ru_nvcsw - before.ru_nvcsw
                  << ' ' << after.ru_nivcsw - before.ru_nivcsw << '\n';
    }
};
