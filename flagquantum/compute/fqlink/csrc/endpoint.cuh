// Persistent RC or UC connection with a bounded device loop per user batch.
// Control messages use stdin/stdout. Only the GPU touches live WQEs and CQEs.
#pragma once

namespace {
enum class Direction { send, receive, rpc, serve };

struct Sample {
    Tick start, end;
    Byte slot[width];
};
static_assert(sizeof(Sample) == 80);

__global__ void arm_batch(DeviceQueue q, Buffers *buf, Word first, Word credits) {
    if (!credits) {
        post_receive(q, buf, first);
        return;
    }
    // UC has no receiver-not-ready retry. Arm distinct slots before READY.
    for (Word i = 0; i < credits; ++i) {
        auto wqe = reinterpret_cast<volatile Word *>(q.rq + ((first + i) % q.rq_count) * 16);
        segment(wqe, q.key, buf[i].rx);
    }
    publish(q.db, (first + credits) & 0xffff);
}

__global__ void transfer_batch(DeviceQueue q, Buffers *buf, Table table, Direction mode,
                               Sample *rows, Word count, Progress *state, bool uc) {
    Progress p = *state;
    for (Word i = 0; i < count; ++i) {
        Sample &row = rows[i];
        if (mode == Direction::send || mode == Direction::rpc) {
            for (Word j = 0; j < width; ++j) buf->tx[j] = row.slot[j];
            if (mode == Direction::rpc) post_receive(q, buf, p.received);
            row.start = device_time();
            post_send(q, buf, p.sent);
            if (!drain(q, p, p.sent + 1, p.received + (mode == Direction::rpc))) break;
            row.end = device_time();
            if (mode == Direction::send) continue;
        } else {
            // The next receive may complete before the previous send.
            Word expected = mode == Direction::serve ? p.received : 0;
            if (!drain(q, p, expected, p.received + 1)) break;
            row.start = device_time();
        }
        for (Word j = 0; j < width; ++j) row.slot[j] = buf[uc ? i : 0].rx[j];
        if (mode == Direction::rpc) continue;
        if (mode == Direction::serve && !dispatch(row.slot, buf->tx, width, table)) {
            p.error = 6;
            break;
        }
        if (!uc && i + 1 < count) post_receive(q, buf, p.received);
        if (mode == Direction::serve) {
            post_send(q, buf, p.sent);
            if (i + 1 == count && !drain(q, p, p.sent + 1, p.received)) break;
        }
        row.end = device_time();
    }
    *state = p;
}

static void endpoint_session(const char *device, int index, Table table,
                             const std::string &role, bool uc) {
    check(!uc || role == "send" || role == "receive", "UC supports one-way SEND only");
    check(role == "send" || role == "receive" || role == "rpc" || role == "serve",
          "unknown endpoint role");
    const auto mode = role == "send" ? Direction::send : role == "receive" ?
        Direction::receive : role == "rpc" ? Direction::rpc : Direction::serve;
    const bool source = mode == Direction::send || mode == Direction::rpc;
    Endpoint ep;
    Mappings maps;
    maps.validate();
    ep.open(device, true, false, false, uc);
    ep.connect(index, false);
    auto q = maps.bind(ep);
    constexpr Word capacity = 65536;
    Sample *data{};
    Progress *state{};
    gpu(cudaMalloc(&data, capacity * sizeof(Sample)));
    gpu(cudaMalloc(&state, sizeof(Progress)));
    gpu(cudaMemset(state, 0, sizeof(Progress)));
    std::cout << "connected" << std::endl;
    Word total = 0, count = 0;
    while (std::cin >> count && count) {
        check(count <= (uc ? uc_capacity : capacity) && total <= 0x7fffffff - count && std::cin.get() == '\n',
              "invalid endpoint batch");
        std::vector<Sample> rows(count);
        if (source) {
            for (auto &row : rows)
                check(bool(std::cin.read(reinterpret_cast<char *>(row.slot), width)),
                      "truncated input slot");
            gpu(cudaMemcpy(data, rows.data(), count * sizeof(Sample), cudaMemcpyHostToDevice));
        } else {
            arm_batch<<<1, 1>>>(q, ep.buf, total, uc ? count : 0);
            gpu(cudaGetLastError());
            gpu(cudaDeviceSynchronize());
        }
        start_barrier();
        transfer_batch<<<1, 1>>>(q, ep.buf, table, mode, data, count, state, uc);
        gpu(cudaGetLastError());
        Progress progress{};
        gpu(cudaMemcpy(&progress, state, sizeof(progress), cudaMemcpyDeviceToHost));
        total += count;
        check(!progress.error && progress.sent == (mode == Direction::receive ? 0 : total)
              && progress.received == (mode == Direction::send ? 0 : total),
              "endpoint dispatch or completion failed");
        gpu(cudaMemcpy(rows.data(), data, count * sizeof(Sample), cudaMemcpyDeviceToHost));
        std::cout.write(reinterpret_cast<const char *>(rows.data()), count * sizeof(Sample));
        check(bool(std::cout.flush()), "cannot report endpoint batch");
    }
    gpu(cudaFree(state));
    gpu(cudaFree(data));
}
} // namespace
