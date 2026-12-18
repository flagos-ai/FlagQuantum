// Optional oracle built against the external CUDA-Q Realtime 0.17.0 SDK.
// Emit a request, check the peer's response, then dispatch the peer's request.
#include <cudaq/realtime/daemon/dispatcher/cudaq_realtime.h>
#include <cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

using namespace cudaq::realtime;
namespace {
constexpr size_t size = 64;
constexpr uint32_t echo_id = fnv1a_hash("echo");
constexpr uint8_t message[] = {0, 0x80, 0xff, 7, 0};
constexpr uint64_t timestamp = 0x1020304050607080ULL;

void echo(const void *input, void *output, size_t capacity) {
    RPCHeader h{};
    std::memcpy(&h, input, sizeof(h));
    if (h.magic != RPC_MAGIC_REQUEST || h.arg_len > capacity - sizeof(h))
        return;
    RPCResponse result{RPC_MAGIC_RESPONSE, 0, h.arg_len, h.request_id, h.ptp_timestamp};
    std::memcpy(output, &result, sizeof(result));
    std::memcpy(static_cast<uint8_t *>(output) + sizeof(result),
                static_cast<const uint8_t *>(input) + sizeof(h), h.arg_len);
}

#define REQUIRE(call) do { if ((call) != CUDAQ_OK) { \
    std::fprintf(stderr, "CUDA-Q error in %s\n", #call); return 1; \
} } while (0)
} // namespace

int main(int argc, char **) {
    uint8_t rx[size]{}, tx[size]{};
    uint64_t ready = 0, done = 0;
    cudaq_ringbuffer_t ring{};
    ring.rx_data_host = rx;
    ring.tx_data_host = tx;
    ring.rx_flags_host = &ready;
    ring.tx_flags_host = &done;
    ring.rx_stride_sz = ring.tx_stride_sz = size;
    if (argc == 1) {
        REQUIRE(cudaq_host_ringbuffer_write_rpc_request(
            &ring, 0, echo_id, message, sizeof(message), 123, timestamp));
        return std::fwrite(rx, 1, size, stdout) == size ? 0 : 1;
    }
    if (std::fread(tx, 1, size, stdin) != size || std::fread(rx, 1, size, stdin) != size)
        return 2;
    RPCResponse result{};
    std::memcpy(&result, tx, sizeof(result));
    if (result.magic != RPC_MAGIC_RESPONSE || result.status != 0 ||
        result.request_id != 123 || result.ptp_timestamp != timestamp ||
        result.result_len != sizeof(message) ||
        std::memcmp(tx + sizeof(result), message, sizeof(message)))
        return 3;
    std::memset(tx, 0, size);

    cudaq_dispatch_manager_t *manager{};
    cudaq_dispatcher_t *dispatcher{};
    cudaq_dispatcher_config_t config{};
    config.dispatch_path = CUDAQ_DISPATCH_PATH_HOST;
    config.num_slots = config.num_blocks = 1;
    config.slot_size = size;
    cudaq_function_entry_t entry{};
    entry.function_id = echo_id;
    entry.dispatch_mode = CUDAQ_DISPATCH_HOST_CALL;
    entry.handler.host_fn = echo;
    cudaq_function_table_t functions{&entry, 1};
    volatile int shutdown = 0;
    uint64_t processed = 0;
    REQUIRE(cudaq_dispatch_manager_create(&manager));
    REQUIRE(cudaq_dispatcher_create(manager, &config, &dispatcher));
    REQUIRE(cudaq_dispatcher_set_ringbuffer(dispatcher, &ring));
    REQUIRE(cudaq_dispatcher_set_function_table(dispatcher, &functions));
    REQUIRE(cudaq_dispatcher_set_control(dispatcher, &shutdown, &processed));
    REQUIRE(cudaq_dispatcher_start(dispatcher));
    cudaq_host_ringbuffer_signal_slot(&ring, 0);
    auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (cudaq_host_ringbuffer_poll_tx_flag(&ring, 0, nullptr) == CUDAQ_TX_EMPTY &&
           std::chrono::steady_clock::now() < limit)
        std::this_thread::yield();
    bool complete = cudaq_host_ringbuffer_poll_tx_flag(&ring, 0, nullptr) == CUDAQ_TX_READY;
    cudaq_host_ringbuffer_clear_slot(&ring, 0);
    __atomic_store_n(&shutdown, 1, __ATOMIC_RELEASE);
    REQUIRE(cudaq_dispatcher_stop(dispatcher));
    REQUIRE(cudaq_dispatcher_destroy(dispatcher));
    REQUIRE(cudaq_dispatch_manager_destroy(manager));
    return complete && processed == 1 && std::fwrite(tx, 1, size, stdout) == size ? 0 : 4;
}
