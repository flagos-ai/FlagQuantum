# FQLink developer preview

Start with the [evaluation guide](EVALUATION.md) for a CPU smoke test,
expected output and optional offline GPU → FPGA capture analysis.

Run a native service from a source checkout on macOS or Linux. This
single-device experiment owns worker lifecycle, shared-memory slot exchange
and compiled handlers. The standard-library wire contract stays in
[compute.realtime](../realtime/README.md). No root API, quantum execution
mode or device capability is registered.

For network transport, see [GPU endpoints for application data](#gpu-endpoints-for-application-data).

## Run locally

Use Python 3.10–3.12 and a C++17 compiler named `c++`. Both backends use
the standard library and the sibling realtime protocol package. Neither
requires Torch or CUDA-Q. The CPU path also works without a GPU toolkit.
Run from the repository root. To verify isolation, use
`python -S -m examples.fqlink.echo` with site packages disabled.

```bash
python -m examples.fqlink.echo
python -m examples.fqlink.fpga_emulator
python -m examples.fqlink.feedback
python -m benchmarks.fqlink.bench_dispatch --samples 1000
python -m pytest -q tests/unit/test_fqlink_protocol.py tests/integration/test_fqlink_service.py
```

Expect `b'hello'`, four verified requests across three slots, and three
rounds ending in state zero. The last example corrects a simulated classical
bit from five observations. It does not run a quantum decoder.

The internal entry points are `Server` and `Controller`. Put service startup
under a main guard because the worker uses multiprocessing spawn.

```python
from flagquantum.compute.fqlink import Controller, Server

if __name__ == "__main__":
    server = Server(slot_count=4, slot_size=64)
    server.register("readout", "majority_vote")
    with server:
        result = Controller(server).call("readout", b"\x07", request_id=1)
        print(result[0])  # 1
```

## Ownership and failure behavior

Each start compiles the selected backend into a private temporary directory
and spawns a worker that loads it through ctypes. Use a trusted compiler and
checkout. Native sources are required at runtime. The preview targets source
checkouts only. Compilation and startup are outside the sample window.

One producer publishes a batch of at most `slot_count` fixed-size slots.
A pipe transfers ownership of the shared RX/TX range and signals completion.
Only one batch is outstanding. Each ring is limited to 64 MiB. A malformed
frame rejects the entire batch. There is no automatic retry or exactly-once
guarantee. A lost completion invalidates the session. Restart with fresh
rings before submitting more requests. The configurable timeout bounds the
wait for completion, not startup, scheduling or shutdown.

To change a handler, update the compiled table and dispatch in
`csrc/dispatch.h`, mirror registration in `native.py` and `server.py`, and
exercise both devices with the same frame tests. Echo accepts opaque bytes.
Majority vote consumes one byte, counts its five low bits and returns one
byte. Negative statuses follow the local protocol. Registration accepts one
wire name per compiled entry point.

## Protocol evidence

The header vectors in the unit test were emitted on a little-endian host
using the upstream [CUDA-Q dispatcher header](https://github.com/NVIDIA/cuda-quantum/blob/41ad9d18815e212204330a03545199ed40098a29/realtime/include/cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h).
To regenerate, compile the following with C++17 and that revision's
`realtime/include` directory on the include path. Pipe stdout to
`xxd -p -c 24`.

```cpp
#include <cudaq/realtime/daemon/dispatcher/dispatch_kernel_launch.h>
#include <cstdio>
#include <initializer_list>
using namespace cudaq::realtime;
int main() {
    for (auto name : {"echo", "majority_decode"}) {
        RPCHeader h{RPC_MAGIC_REQUEST, fnv1a_hash(name), 1, 0x12345678,
                    0x0102030405060708ULL};
        RPCResponse r{RPC_MAGIC_RESPONSE, 0, 1, h.request_id, h.ptp_timestamp};
        std::fwrite(&h, 1, sizeof(h), stdout);
        std::fwrite(&r, 1, sizeof(r), stdout);
    }
}
```

These samples cover the two hashes and packed headers. They do not establish
runtime ABI, arbitrary payload, transport or firmware compatibility.

## Host-staged CUDA service

Use Linux with a recent nvcc supporting C++17 and `-arch=native`. Select one
GPU with compute capability 7 or higher, concurrent managed access and no
kernel watchdog. The persistent single-thread kernel polls a system-scope
atomic in managed memory. The host worker stages each batch between process
shared memory and managed rings. A missing toolkit or failed initialization
is an error. There is no CPU fallback.

```bash
FQLINK_TEST_CUDA=1 python -m pytest -q tests/integration/test_fqlink_service.py
python -m examples.fqlink.echo --device cuda
python -m benchmarks.fqlink.bench_dispatch --device cuda
```

Benchmark percentiles cover simulated controller calls including Python,
IPC, copies and validation. No FPGA, network, DMA, PTP timing or physical
feedback is involved. Do not compare these times with hardware round trips.

## Device-resident controller experiment

Run with one visible SM70+ GPU without a kernel watchdog. This path needs
nvcc but neither a CUDA-Q installation nor a network. From the source root:

```bash
python -S -m benchmarks.fqlink.bench_gpu --mode forward
python -S -m benchmarks.fqlink.bench_gpu --mode unified
python -S -m benchmarks.fqlink.bench_gpu --mode unified --handler majority_vote --depth 7
FQLINK_TEST_CUDA=1 python -m pytest -q tests/integration/test_fqlink_gpu.py
```

The Python entry point `flagquantum.compute.fqlink.gpu.measure` builds a
bounded native executable. Its warm-up and measurement launches each keep
two warps resident in one block. One lane generates requests and checks
responses. A lane in the other warp runs a persistent service. Both use
device memory. A release store publishes a request, the service acquires it,
writes TX and releases the slot. The controller acquires completion and
validates the reply before reusing the slot. The host reads only batch
statistics and timings. This finite experiment does not change how a Python
`Server` call is staged.

- Forward copies the complete 25-byte request to TX without dispatch.
- Unified consumes, dispatches and publishes in one service loop. Each
  request carries a one-byte payload and a distinct sequence number. The
  controller checks the reply header and payload, including the five-bit
  majority against an independent population count. A mismatch fails the run.
- The first 256 calls warm up the device. `%globaltimer` measures publication
  to controller observation in nominal nanoseconds. The report includes
  nearest-rank percentiles and population standard deviation. Throughput uses
  the entire measured batch including generation and verification. Depth
  controls outstanding calls (1–256). Depth above one includes queueing.
  Compare like depths. Timings exclude compilation and host copies.
- These are same-GPU measurements. They exclude network and FPGA latency,
  and do not demonstrate physical feedback or NVQLink performance parity.

## Optional CUDA-Q host interoperability

Set `FQLINK_CUDAQ_ROOT` to a trusted CUDA-Q Realtime **0.17.0** SDK root
containing `include/` and `lib/libcudaq-realtime.so`, and `CUDA_HOME` to
the CUDA toolkit. The peer is compiled only by the opt-in integration test.

```bash
FQLINK_TEST_CUDA=1 python -m pytest -q tests/integration/test_fqlink_cudaq.py
```

The SDK writes a binary echo request through its host ring helper and checks
the FQLink reply. In reverse, the SDK host dispatcher consumes an FQLink
request with a full 40-byte payload, and Python checks the result and IDs.
Frames travel through the test process. No shared NIC, ABI drop-in, CUDA-Q
GPU dispatcher or compatibility with other SDK versions is implied.

## RDMA inventory

`python -S -m examples.fqlink.probe` reads local Linux sysfs attributes.
An empty list means no visible ports. Even an active Ethernet port does
not establish a peer route or GPUDirect support. `transport.RdmaBridge`
describes future adapter lifecycle only. It does not register memory or
transmit traffic. A real adapter must translate the device-only experiment's
interleaved slots and device-scoped flags to its own DMA visibility protocol.

## Two-host RoCEv2 experiment

This separate, opt-in native benchmark sends FQLink frames over a reliable
connected verbs queue pair. It does not change `Server` or implement the
FPGA-specific `RdmaBridge`. Use two trusted Linux hosts with a working RoCEv2
route, compatible CUDA toolkits, libibverbs development headers with
`ibv_query_gid_ex`, GNU timeout and noninteractive SSH. For the GPU run,
select idle GPUs with supported GPUDirect RDMA peer registration. Match the
NIC to each GPU using the local topology. This version uses NIC port 1.

Build on **each** peer from the same source revision. Adjust the GPU target
for the selected hardware and use a private deployment directory.

```bash
mkdir -p "$HOME/fqlink-bin"
nvcc -std=c++17 -O2 -arch=sm_90 flagquantum/compute/fqlink/csrc/rdma.cu \
    -libverbs -lcuda -o "$HOME/fqlink-bin/peer"
```

On the coordinator, substitute the SSH aliases, absolute binary paths,
verbs device names, physical GPU indices and RoCEv2 GID indices for each
peer. The coordinator needs only Python and SSH for the benchmark.

```bash
for memory in host gpu; do
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --memory "$memory" --samples 10000
done
```

To run the opt-in integration test, supply the same five fields per peer.

```bash
export FQLINK_RDMA_CLIENT="node-a /home/user/fqlink-bin/peer mlx5_0 0 3"
export FQLINK_RDMA_SERVER="node-b /home/user/fqlink-bin/peer mlx5_0 0 3"
FQLINK_TEST_RDMA=1 python -m pytest -q tests/integration/test_fqlink_rdma.py
```

SSH carries endpoint setup, barriers and measurements. The NIC carries the
64-byte SEND/RECV frames. The default RPC workload alternates between one-byte echo
and five-bit majority vote, with one outstanding request. The client checks
the correlation fields, status and expected payload for every reply. Failed
registration, an invalid completion, a timeout or a mismatch invalidates
the run. These SEND/RECV modes expose no remote address or key.

- Host mode registers CPU memory and dispatches on the CPU.
- GPU mode registers a CUDA allocation on each peer with local write access,
  disables mlx5 scatter-to-CQE and never falls back to host payload buffers.
  Device kernels generate requests, dispatch and check replies. The CPU
  polls completions and submits CUDA work after a receive, then waits for
  the kernel before posting the send. Only an error count returns from
  device to host. This path uses host control on every request.
- In host and gpu modes the client steady clock measures from posting the send through local
  send and reply completions. Exclude 64 warm-up RPCs, connection setup,
  client request generation and response validation. Report nearest-rank
  percentiles and population standard deviation in nanoseconds. The modes
  change compute placement as well as buffer placement. Their difference
  cannot isolate the cost of DMA. No FPGA or physical feedback is involved.

### Tagged host and GPU write loopbacks

Compare three modes on the same trusted, isolated fabric. All use one
outstanding request, RC RDMA Write, 64 bytes each way, sixteen nonzero
16-bit tags and sixteen 16-bit data fragments. The client prepares the
same logical request for each mode. Both loopbacks return those 32 logical
bytes unchanged and check every byte after timing. No handler runs in
either loopback. Send completions are checked every 16 writes and for the
last partial batch. There are no receive CQEs.

| Benchmark | Memory | Queue owner and timing |
| --- | --- | --- |
| `host_write` | `host` | CPU verbs, inline write, client steady clock |
| `bf_loopback` | `vram` | GPU BlueFlame, client GPU global timer |
| `bf_rpc` | `vram` | GPU BlueFlame with echo and majority dispatch |

For `host_write`, the ordinary verbs build is sufficient. Each NIC must
support 64 inline bytes and at least 16 outstanding send entries. Use the
SM90 mlx5 build described below to run all three. Each mode grants the
other peer remote write access to one temporary 64-byte receive slot.
Run only between trusted peers. Addresses and keys go over SSH.

```bash
for mode in host_write bf_loopback bf_rpc; do
    memory=vram
    if [ "$mode" = host_write ]; then memory=host; fi
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --memory "$memory" --benchmark "$mode" --samples 10000
done
```

With the endpoint variables above, enable `FQLINK_TEST_RDMA=1` and
`FQLINK_TEST_WRITE=1` for the host test. Add `FQLINK_TEST_VRAM=1` and
`FQLINK_TEST_PUSH=1` for the BlueFlame test.

Report full RTT, without halving it. Host timing starts before inline
submission with the frame already tagged and ends after polling a matching
reply snapshot. GPU timing includes tag assembly and reply decoding.
Client verification follows the stop timestamp. The host result includes
CPU work and memory access. CPU placement and scheduling can affect it.
The GPU loopback copies the whole decoded frame instead of constructing
a handler response. Differences between modes cannot isolate fabric,
PCIe or handler latency. None establishes a physical lower bound.

### Host requests to a BlueFlame GPU server

Use `--memory host_to_vram` for a CPU initiator and a persistent GPU
responder on separate hosts. Both peers must trust each other and grant
temporary remote write access to one 64-byte receive slot each. The client
uses the basic verbs path with inline sends. The server needs the SM90
BlueFlame build and hardware described below. The client GPU index is a
required CLI field but the host path does not initialize a CUDA device.

```bash
for mode in bf_loopback bf_rpc; do
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --memory host_to_vram --benchmark "$mode" --samples 100000
done
FQLINK_TEST_RDMA=1 FQLINK_TEST_VRAM=1 FQLINK_TEST_WRITE=1 FQLINK_TEST_PUSH=1 \
    python -m pytest -q tests/integration/test_fqlink_rdma.py -k host_to_vram
```

The client steady clock measures full RTT from inline submission through
arrival of a reply with all sixteen tags matching, including any required
send completion. After the stop timestamp the client verifies the full
echoed frame for `bf_loopback`. For `bf_rpc` it decodes that same snapshot
and checks response type, status, correlation fields and the alternating
echo or majority result. The host never runs the server handler. The JSON
reports per-role memory and queue ownership. BlueFlame, submission fences,
collapsed completions and SM clocks refer to the server only. This setup
contains no FPGA, quantum feedback or real-time deadline guarantee.

For a network comparison keep the server, GID index, CPU affinity policy
and frame size fixed. Compare `host_write` with host memory on both ends
and both mixed modes. Record the LLDP chassis IDs for **each physical
member** of the selected bond, for example using `networkctl lldp` where
available. A shared pair of adjacent switches does not identify the member
or exact route taken by a particular flow. Changing clients can also change
CPU load, NIC behavior and scheduling. Rotate the order and report the
range across runs, including tail percentiles.

#### Select a live queue pair at startup

For `--memory host_to_vram --benchmark bf_rpc`, build **both** peers with
`FQLINK_MLX5` to enable the optional selector. The client uses host verbs.
The server runs the same GPU handlers for probes and measured requests.
Use the trusted setup above. All candidates expose separate temporary
64-byte receive slots until the process exits. No network settings change.

```bash
for n in 1 2 4 8; do
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --memory host_to_vram --benchmark bf_rpc --samples 100000 \
        --qp-candidates "$n" --probe-samples 256
done
```

Omit both flags to retain the original one-QP protocol. Set
`--qp-candidates 1` for a timed baseline with no probes. Values 2 through
8 create independent connections and probe them serially. Each gets 64
warm-ups plus `--probe-samples` requests (default 256, a multiple of 16
from 16 through 4096). The client ranks nearest-rank P50, then P99, then
the zero-based candidate index. A failed candidate invalidates the run.

The first winner warm-up announces the choice in its existing receive slot.
The server checks the new tag and continues the same send queue counters.
Both peers must report the same index. The winner runs 64 new warm-ups
followed by the requested independent samples. Probe and warm-up latencies
are excluded from `latency_ns`, which describes steady-state RTT only.
The completion counts in the main report cover the winner's fresh warm-ups
and measured requests. `qp_selection` separately records probe counts,
scores and client steady-clock durations in nanoseconds.

| Field | Accounting boundary |
| --- | --- |
| `setup_and_barrier_ns` | Client main entry through all QP creation, descriptor exchange and start barrier |
| `probe_and_rank_ns` | All candidate warm-ups, timed probes, validation and ranking, including waits between candidates |
| `winner_warmup_ns` | Winner handoff, preparation and 64 new warm-ups |
| `startup_ns` | Sum of those three intervals |
| `first_verified_request_ns` | Client main entry through verification of the first independent sample |
| `measured_loop_ns` | Post-startup request loop including preparation and validation |
| `client_total_ns` | Startup plus measured loop, before reporting and teardown |
| `client_amortized_ns` | Client total divided by measured requests only |
| `coordinator_wall_ns` | Coordinator measurement including SSH startup, peer execution, result transfer and collection |
| `coordinator_amortized_ns` | Coordinator wall time divided by measured requests only |

The coordinator and client windows overlap. Never add them together. The
probe sum in each score is already inside the selection interval. Compare
equal request counts with the timed one-QP baseline. Include the difference
in setup and warm-up costs as well as probes. A faster median alone does
not establish lower session cost. Each fresh connection can take a
different path. No latency bound or automatic failover is implied.

#### Reuse connections across benchmark tasks

The optional session driver keeps both native peers, candidate QPs, memory
registrations and the selected queue pair alive across commands. Use the
same isolated, trusted host-to-GPU setup above. Both binaries need mlx5
and a C++17 thread runtime (add `-Xcompiler=-pthread` to the nvcc command).
The original one-shot command and its timeout remain available.

```bash
python -S -m benchmarks.fqlink.session \
    --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
    --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
    --qp-candidates 8 --probe-samples 256 --tasks 100000 10000000 100000
```

For live use, the coordinator accepts one task at a time.

```python
from benchmarks.fqlink.bench_rdma import Peer
from benchmarks.fqlink.session import open_session

client = Peer("node-a", "/home/user/fqlink-bin/peer", "mlx5_0", 0, 3)
server = Peer("node-b", "/home/user/fqlink-bin/peer", "mlx5_0", 0, 3)
with open_session(client, server, candidates=8) as (session, initialization):
    first = session.run(100000)
    second = session.run(10000000)
```

By default a worker per candidate creates resources, then connects after
ordered descriptor exchange. Use `--serial` or `parallel=False` for an
otherwise identical serial control. Probe ranking stays serial. The
initialization record covers one selection, 64 new warm-ups and 16
validation calls on the winner. The role-specific creation and connection
timers omit descriptor exchange and overlap between peers. The coordinator
open timer includes SSH and the startup validation.

By default each task launches a fresh GPU kernel on the same QP. There is no polling
kernel between tasks. The native peers wait for the next command on stdin
until the context closes or the channel disconnects. Only this session
mode disables the one-shot 90-second process timer. Per-operation completion
and arrival timeouts remain active. Use one owner and close the context
when finished. A failed command invalidates the session.

Tasks take 16 through 10,000,000 measured requests in multiples of 16 to
retire full completion batches. Each includes 64 additional warm-ups.
Open a fresh session before the next sequence would exceed 2,147,483,647.
The coordinator checks both registered QP numbers, the selected index and
the continuous per-QP request sequence at each boundary. Task warm-up, host loop
and coordinator timing are separate. The CLI wall time includes startup,
tasks, reporting and shutdown. Its denominator excludes probes and warm-ups.

The client records every RTT in memory and sorts only after the final
verified response. Nearest-rank P50, P99, P99.9, P99.99 and maximum are in
nanoseconds, both overall and in successive windows of 100,000 samples.
The last window may be shorter. `above_10us` counts RTTs strictly above
10,000 ns. A transport timeout or incorrect result fails the task instead
of emitting a partial success. These metrics cover synthetic echo and
majority RPCs without an FPGA or quantum controller.

### Optional GPU-initiated mlx5 path

Both GPU-initiated modes use GPU payload buffers and remove CPU posting,
polling and per-call kernel launches. Use `--memory gpu` for the CPU-driven
GPU payload baseline.

| Option | Queue storage and doorbell records | Setup |
| --- | --- | --- |
| `--memory device` | CUDA-mapped host memory | [mlx5dv_init_obj](https://man7.org/linux/man-pages/man3/mlx5dv_init_obj.3.html) on provider queues |
| `--memory vram` | GPU memory | DevX CQ and QP with GPU UMEM and a non-cached UAR (BlueFlame for `bf_loopback`, `bf_rpc` and `bf_profile`) |

The VRAM mode requires DevX access and a driver that can register GPU
allocations with `mlx5dv_devx_umem_reg`. It uses three 64 KiB aligned
regions for the combined receive and send rings, the completion ring and
the doorbell records. Only the NIC doorbell register uses a CUDA MMIO
mapping. DevX setup errors stop the run without changing modes.

This experiment requires Linux, CUDA with SM80+ support, native
GPUDirect write ordering for the owning device, an mlx5 direct-verbs provider
and permission to map the process's own user access region into CUDA. Select
a compute GPU without a kernel watchdog. No DOCA or NVSHMEM install is needed.

Build on both peers, adjusting the target for the selected GPU:

```bash
nvcc -std=c++17 -O2 -arch=sm_90 -DFQLINK_MLX5 \
    flagquantum/compute/fqlink/csrc/rdma.cu \
    -lmlx5 -libverbs -lcuda -o "$HOME/fqlink-bin/peer"
```

Use the same coordinator arguments as above, changing the memory option to
`device` or `vram`. With both peer environment variables set, run the hardware
tests below. Omit `FQLINK_TEST_VRAM` on systems without GPU UMEM support.

```bash
FQLINK_TEST_RDMA=1 FQLINK_TEST_MLX5=1 FQLINK_TEST_VRAM=1 python -m pytest -q tests/integration/test_fqlink_rdma.py
```

The CPU establishes a single RC queue pair per peer. In both GPU-initiated
modes the server GPU posts the first receive
before the startup barrier. Each peer launches a single-lane persistent
kernel for the complete exchange, with the host waiting in blocking sync.
The GPU publishes descriptors, rings the NIC doorbell, checks completion
ownership, opcode, length and counter, then advances the CQ consumer.
The client also validates the RPC result. There is no CPU proxy or fallback.

The SEND/RECV path accepts only the tested layout (64-byte SQ stride, 16-byte RQ
stride, 64-byte uncompressed CQEs, no scatter-to-CQE). It uses one
outstanding RPC, one queue owner and fixed 64-byte slots. It does not
support shared queues or out-of-order request processing. A five-second
device polling deadline and the coordinator's remote timeout bound failures.
The wrap test checks 70,064 sends and receives on each peer, covering the
16-bit WQE counter rollover. Both peers must report the exact expected
completion counts before the coordinator emits any latency results.

In the default RPC benchmark the client reads the GPU global timer
before publishing the send and after both completions. Timings exclude client generation and validation.
The report identifies the queue owner, storage, clock and verified counts including
warm-up. Host-controlled measurements use a different clock and software
boundary. Results characterize these implementations on the selected route,
without an FPGA or a QPU. GPU initiation alone does not guarantee lower RTT.

### GPU network diagnostics

Use the same trusted hosts and mlx5 build. Check the GPU to NIC paths on
both hosts before running a comparison. The topology command parses the
NIC legend from `nvidia-smi topo -m`. A PIX path crosses at most one PCIe
bridge. The path describes local connectivity, not network switch hops.
The coordinator sets CUDA device order to PCI bus order. Rebuild both peers
from the same revision as the coordinator before running inline modes.
Pass `--probe /absolute/client/peer /absolute/server/peer` to
`bench_topology` to measure dependent GPU loads from device memory and
CUDA-mapped pinned host memory. Each path warms one pass, then times a
4,096-step dependent chain with 128-byte spacing. The local working set
can be cached. These averages include load-to-use and loop cost. Mapped
host reads on PCIe systems exercise the host link, without measuring NIC
DMA latency, network time or the duration of an isolated PCIe transaction.

```bash
python -S -m benchmarks.fqlink.bench_topology \
    --client node-a 0 mlx5_0 --server node-b 0 mlx5_0
for benchmark in rpc inline_rpc loopback doorbell breakdown; do
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --memory vram --benchmark "$benchmark" --samples 10000
done
```

| Benchmark | What the client measures |
| --- | --- |
| `rpc` (default) | Uninstrumented alternating echo and vote RPC RTT |
| `inline_rpc` | Full RPC via inline SEND/RECV and selective send completions |
| `write_rpc` | Full RPC via inline RDMA Write with Immediate and selective send completions |
| `poll_rpc` | Inline RDMA Write with a tagged RPC frame, no receive CQEs. Includes polling and decoding the reply. |
| `loopback` | SEND/RECV with a 64-byte tagged echo, no RPC dispatch. Full client validation follows the timed interval. |
| `write` | One-sided 64-byte tagged echo. Both GPUs poll the destination slot. Timing includes detection of all reply words and local send completion. |
| `doorbell` | Instrumented RPC with local GPU MMIO store and trailing system fence intervals on both peers |
| `breakdown` | Same instrumented RPC with all client and server intervals |

The `inline_rpc` and `write_rpc` modes preserve the alternating handlers, sequence
checks, fixed 64-byte frames and one outstanding call. Each WQE occupies
two consecutive 64-byte SQ blocks and embeds the entire frame. Both paths
use a release store for the producer record and system acquire/release
fences around the non-cached MMIO write. The GPU arms 16 receives before
startup, restores eight credits at a time and batches CQ consumer updates.
All receives share one slot, so this requires strictly serialized requests.

The client times from WQE construction through the reply CQE and any
required local send CQE. Each peer requests a send completion every 16
frames and on the last frame, including partial batches. Every reply is
still checked. The rollover test includes 64 warm-ups and 70,001 measured
RPCs, with 4,380 send CQEs and 70,065 receive CQEs per peer. A send CQE
covers the preceding unsignaled sends on the same RC queue. These modes
change several variables together, including the completion boundary.

The experimental `poll_rpc` uses plain RDMA Write and the same selective
send signaling. Neither GPU posts receives or polls receive CQEs.
Each 64-byte slot encodes 32 logical bytes as sixteen 32-bit words. Each
word contains a nonzero 16-bit round tag and two bytes of the frame. A
peer consumes the same snapshot it checked, only after every word has the
current tag. Strict alternation prevents a second writer or a later round
from overwriting the slot during a read. Tags cycle after 65,535 calls.
The echo and vote handlers use the 24-byte header and one payload byte.
The remaining padding is reconstructed as zero. This encoding is specific
to these benchmarks and cannot be sent to an unmodified CUDA-Q peer.
The rollover test verifies 70,065 arrivals per peer and zero receive CQEs.

The inline and staged RPC modes report `effective_sm_mhz` for each peer using the
ratio of SM cycles to elapsed GPU timer nanoseconds over the measured loop
after warm-up. This includes local validation and waiting. The two GPUs
use independent clocks. No clock or power settings are changed.

The `write`, `write_rpc`, `poll_rpc`, `staged_rpc`, `doca_rpc` and collapsed
send experiments below grant remote write access. Use an isolated,
trusted fabric. Each process registers exactly its 64-byte receive slot for
remote write, exchanges its address and temporary key over SSH, and releases
the registration at teardown. No remote reads or atomics are granted. To run
a write case, repeat the command with `--benchmark write`,
`--benchmark write_rpc` or `--benchmark poll_rpc`. Integration tests require the additional opt-in `FQLINK_TEST_WRITE=1` alongside
`FQLINK_TEST_RDMA=1 FQLINK_TEST_VRAM=1`. The raw `write` test has a local
send completion and no receive CQE. All sixteen words must match the current round before
a peer proceeds. This test cannot carry arbitrary RPC data.
The `write_rpc` mode uses the original RPC frame and a receive CQE with
the round number in the immediate field. It checks the opcode, byte count,
receive counter and round before consuming the frame.

For `breakdown` and `doorbell`, the `stages_ns` percentiles use the local GPU clock on each side. Client
RTT spans send preparation (including the first system fence), doorbell
store with trailing fence, and waiting for both completions. The last
interval overlaps server work. Server measurements start after accepting
the request and cover dispatch, rearming RX (skipped on the final request)
and send submission. Do not sum percentiles, subtract timestamps across
GPUs or interpret MMIO timing as NIC acknowledgement latency. Profiling
changes execution time. Compare against `rpc` on the same route. Both
loopbacks include GPU and NIC work and do not establish a wire latency
floor or measure a quantum controller.

### Collapsed send completion experiments

These opt-in variants keep the inline payload, serialized tagged RPC and
64-byte remote write slot of `poll_rpc`. Build with `FQLINK_MLX5`. The
FQLink variants do not require the optional GPUNetIO library.

| Mode | Send completion | Doorbell sequence | Fence scope before MMIO |
| --- | --- | --- | --- |
| `poll_rpc` | Ordinary CQ | Record then notify | System |
| `collapsed_rpc` | Latest CQE | Record then notify | System |
| `early_rpc` | Latest CQE | Notify, update record, notify again | System |
| `gpu_fence_rpc` | Latest CQE | Notify, update record, notify again | GPU |
| `packed_rpc` | Latest CQE | Same as `gpu_fence_rpc`, packed frame I/O | GPU |
| `bf_rpc` | Latest CQE | Push inline WQE, update record, notify for recovery | GPU |
| `bf_profile` | Latest CQE | Instrumented `bf_rpc` | GPU |

A collapsed send CQ uses the mlx5 CQC collapsed and overrun bits. The NIC
replaces the first entry with the latest completion. The GPU checks the
opcode and the exact 16-bit counter for the first block of the signaled
WQE. Each WQE uses two blocks. The single producer retires each signaled
tail before posting the next signaled tail, including across counter
wrap and the final partial batch. This would be unsafe with competing
producers or a shared receive CQ. The five-second polling deadline also
applies to a missing collapsed completion.

`early_rpc` and `gpu_fence_rpc` send the same non-cached MMIO notification twice so
the NIC can start before the producer record update and recover after it.
The record uses a relaxed system store. The comparison with `collapsed_rpc`
therefore changes the whole submission sequence. Only the comparison of
these two modes isolates the fence scope. MMIO and completion reads
retain system scope in both cases.

The GPU-scope path is experimental and limited to SM90 and ConnectX-7
(part 4129), with the existing native GPUDirect ordering checks, a single
owner and GPU-resident queues. It follows the early doorbell approach in
[NVIDIA's GPUNetIO implementation](https://github.com/NVIDIA-DOCA/gpunetio/blob/af636ddca1781162467aaa4881244bb77ad722db/include/device/doca_gpunetio_dev_verbs_qp.cuh).
Do not infer portable device-to-NIC ordering from these measurements.
Validate the exact GPU, NIC, firmware and driver combination. Unsupported
queue setup fails without retrying with the ordinary CQ.

`packed_rpc` uses four 16-byte loads per polling attempt and checks all
16 tags before accepting a frame. It builds a two-block inline WQE from
local scratch space. The responder dispatches the 24-byte header and the
one-byte payload, with zero padding on the wire. Both handlers, the
single outstanding request and the client timing boundary stay the same.

`bf_rpc` adds a BlueFlame push to that path. Build with CUDA 12 or later
and `-arch=sm_90`. The GPU copies the full 128-byte WQE from shared memory
to a 128-byte aligned DevX BlueFlame register using an asynchronous bulk
copy. It retains the send queue copy and a recovery notification. The
network frame remains 64 bytes. Correct replies do not establish how
often the NIC used the push or how many PCIe reads it avoided. These
two-host measurements exclude any FPGA or quantum controller.

#### BlueFlame stage timing

Run `bf_profile` alongside `bf_rpc` on the same route. Only the profile
kernel records additional timestamps. Compare uninstrumented RTTs for
performance decisions. The extra instructions and stores can change timing.

The coordinator checks the sum of the three intervals against each local
total for every measured RPC, then reports percentiles under `stages_ns`.
The client total is the usual `latency_ns`. The server total is
`server_service`, from a decoded request through the recovery notification.

| Stage suffix | Boundary |
| --- | --- |
| `prepare_send` | Build the inline WQE and stage both copies up to the proxy fence |
| `push_and_notify` | Proxy and GPU fences, bulk push, record update, wait and recovery notification |
| `client_wait_reply` | From notification through reply decoding, including any required send completion |
| `server_dispatch` | Request length check and handler execution before reply preparation |

Both GPUs use local global timers. The push interval ends after issuing
the notification and does not measure NIC acceptance. Client wait includes
overlapping work on both peers and the fabric. Do not subtract timestamps
across GPUs, add server service to client RTT or expect independently
computed percentiles to sum to the total.

On the same trusted peers as above, vary only the benchmark argument.
Use the vendor build below to include `doca_rpc` as a separate comparator.

```bash
for mode in poll_rpc collapsed_rpc early_rpc gpu_fence_rpc packed_rpc bf_rpc bf_profile; do
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
        --memory vram --benchmark "$mode" --samples 10000
done
FQLINK_TEST_RDMA=1 FQLINK_TEST_VRAM=1 FQLINK_TEST_WRITE=1 \
    FQLINK_TEST_COLLAPSED=1 FQLINK_TEST_PUSH=1 python -m pytest -q tests/integration/test_fqlink_rdma.py
```

### Optional NVIDIA GPUNetIO comparison

The external dependency is NVIDIA's [open-source GPUNetIO and Verbs
implementation](https://github.com/NVIDIA-DOCA/gpunetio/tree/af636ddca1781162467aaa4881244bb77ad722db).
Use a separate build on each trusted Linux peer. The example resource
helpers and device headers are revision-specific. The default peer builds
without this dependency. No vendor driver, SDK or system library installation
is performed by these commands. Keep the checkout and the runtime library in
a private directory for the lifetime of the peer.

```bash
d="$HOME/fqlink-bin/gpunetio"
git clone https://github.com/NVIDIA-DOCA/gpunetio.git "$d"
git -C "$d" checkout --detach af636ddca1781162467aaa4881244bb77ad722db
make -C "$d" -j4 lib CUDA_ARCH=90
nvcc -std=c++17 -O2 -arch=sm_90 -DFQLINK_MLX5 -DFQLINK_DOCA \
    -I"$d/include" -I"$d/include/common" -I"$d/include/device" \
    -I"$d/include/host" -I"$d/examples" -I"$d/src" \
    flagquantum/compute/fqlink/csrc/rdma.cu "$d/examples/verbs_common.cpp" \
    -L"$d/lib" -Xlinker -rpath -Xlinker "$d/lib" \
    -ldoca_gpunetio_host -lmlx5 -libverbs -lcuda -o "$HOME/fqlink-bin/peer-doca"
```

Set both peer paths to the new binary. Use the same NIC, GPU and GID on
each host throughout. These modes require the trusted write setup above.
Run on the coordinator with the same isolated fabric and idle devices.

```bash
for mode in doca_rpc staged_rpc poll_rpc staged_rpc poll_rpc doca_rpc poll_rpc doca_rpc staged_rpc; do
    python -S -m benchmarks.fqlink.bench_rdma \
        --client node-a /home/user/fqlink-bin/peer-doca mlx5_0 0 3 \
        --server node-b /home/user/fqlink-bin/peer-doca mlx5_0 0 3 \
        --memory vram --samples 10000 --benchmark "$mode"
done
```

All three cases run the same one-lane persistent CUDA kernel, tagged
64-byte slot, polling decoder, alternating one-byte echo and five-bit vote,
and per-reply validation. The client times send preparation through decoding
the reply and any required send completion. Checks cover the signaled tail
of each group of 16 writes and the last partial group. There are no posted
receives. Each peer shares only its 64-byte remote-write registration.
The comparison uses these data paths.

| Mode | WQE submission and completion | TX placement |
| --- | --- | --- |
| `poll_rpc` | FQLink DevX and ordinary CQ | Inline |
| `staged_rpc` | FQLink DevX and ordinary CQ | 16 registered GPU slots |
| `doca_rpc` | GPUNetIO native GPU SM doorbell and collapsed CQ | 16 registered GPU slots |

The GPUNetIO arm uses the vendor's QP setup, WQE preparation, submission
and collapsed completion polling APIs. It rejects CPU proxy mode. The
coordinator retains the SSH control exchange. The vendor completion wait
is bounded externally by the peer process timeout. The comparison measures
the combined transport implementation, including queue configuration and
ordering. It does not run the vendor's standalone latency example, the
full SDK, an FPGA or NVQLink. Use `FQLINK_TEST_DOCA=1` with the write and
VRAM test flags above and matching peer binaries to include the vendor
rollover case. A non-vendor peer rejects `doca_rpc`.

## GPU endpoints for application data

Use [the GPU example](../../../examples/fqlink/gpu_endpoint.py) for a
user-supplied batch over RoCEv2 RC or UC SEND/RECV. The second GPU can act as a
capture target or as a responding controller. Both peers need the
[mlx5 build](#optional-gpu-initiated-mlx5-path) from this revision, with
CUDA-mapped host queues, GPU payload registration and a trusted
Linux environment. Use GNU timeout and passwordless SSH for remote peers.
No Python service, Torch or CUDA-Q is needed on the peer.

### Try two GPUs

Provision two different hosts. Set the SSH alias, absolute peer executable
path, NIC, GPU index in PCI bus order and RoCEv2 GID index for each.
Replace the values below with your allocation. Run from the checkout root.

```bash
export FQLINK_RDMA_CLIENT="node-a /home/user/fqlink-bin/peer mlx5_0 0 3"
export FQLINK_RDMA_SERVER="node-b /home/user/fqlink-bin/peer mlx5_0 0 3"
python3 -S -m examples.fqlink.gpu_endpoint --count 1024 --tx-csv tx.csv
python3 -S -m examples.fqlink.gpu_endpoint --qp-type uc --count 5
python3 -S -m examples.fqlink.gpu_endpoint --rpc --count 1024
FQLINK_TEST_ENDPOINT=1 python3 -m pytest -q tests/integration/test_fqlink_endpoint.py
```

Each example reports the requested number of completions and verifies every captured slot.
The RPC run also checks every majority result. Choose a new CSV path for
each run. The optional hardware tests include 16-bit queue counter wrap
and a pair of control callbacks backed by GPUs.

### Send application data

```python
from flagquantum.compute.fqlink import Controller, GpuEndpoint, GpuSender

a = GpuEndpoint("/home/user/fqlink-bin/peer", "mlx5_0", 0, 3, host="node-a")
b = GpuEndpoint("/home/user/fqlink-bin/peer", "mlx5_0", 0, 3, host="node-b")
with GpuSender(a, b) as tx:
    tx.send(b"hello")
    tx.send_slots([bytes(64), bytes(range(64))])
    assert tx.completed == 3
    assert tx.peer_samples[1].slot == bytes(range(64))
    print(tx.statistics())

with GpuSender(a, b, rpc=True) as tx:
    client = Controller(tx)
    assert client.call("echo", b"hello", request_id=0) == b"hello"
    assert client.call("majority_decode", b"\x07", request_id=1) == b"\x01"
```

Omit `host` to run that peer locally on Linux. The default one-way
`send` builds one FQLink echo request with a zero-based session ID and
up to 40 bytes of payload. `send_slots` transmits exact 64-byte slots
without inserting headers. Use `Controller.replay` for batches of
[framed requests](../realtime/README.md) in RPC mode. The GPU responder
recognizes `echo` and `majority_decode`. Handler rejections carry a
negative status. Malformed frames can terminate the session.

A session owns one QP per endpoint. Use one caller and one batch at a
time. Submit 1–256 UC or 1–65536 RC slots per batch, up to 2147483647 per session.
Python stages data and collects reports over pipes or SSH. Each batch
launches a GPU loop that posts one message at a time and polls completions.
No CPU is needed between messages within that loop. Generation, staging,
barriers, kernel launch and result transfer contribute to application wall
time. A five-second device polling deadline and a 300-second **whole
native process** lifetime bound experiments. Reconnect before expiry.
Control hooks must implement their own deadlines. A transport error closes
the session. Check remote state before any retry.

### Connect a compatible FPGA

**Migration from #1454.** One-way sessions with an `FpgaEndpoint` now default
to UC (Unreliable Connection) in either direction. For existing reliable
boards pass `qp_type="rc"` explicitly to `GpuSender` or `GpuReceiver`.
Two GPU endpoints default to RC. RPC and serve require RC. Both sides
must use the same type. Rebuild the native peer before using UC.

UC has no transport ACK or retry. A sender completion only accounts for
local work. Check sequence numbers, payloads and overflow counters at
the receiver before treating a batch as delivered. The GPU receiver
posts a separate slot for each message before signaling readiness.
A missing message can time out the receiver even if the sender succeeds.
Use an isolated capture path for bring-up and keep control outputs disabled.

Both modes require **RoCEv2 SEND/RECV**, 64-byte messages,
port 1, path MTU 256, initial SQ/RQ PSNs zero, matching address family
and sufficient receive credits. An RC receiver must return transport ACKs
even when there is no application reply. A passive Ethernet capture,
custom UDP receiver or RDMA WRITE-only endpoint cannot serve this role.
No board firmware, HSB adapter or automatic NVQLink negotiation is included.

Supply two board-specific callbacks. The following function expects a board
driver from the integrator. Its `connect` must consume our `RoceAddress`
(IPv6 GID including IPv4-mapped GIDs, integer QPN), provision the board,
and return its own `RoceAddress`. The board owner handles teardown.

```python
from flagquantum.compute.fqlink import FpgaEndpoint, GpuSender

def send_to_board(gpu, board):
    peer = FpgaEndpoint("receive", board.connect, board.arm_receive)
    with GpuSender(gpu, peer) as tx:
        # Five raw test slots for a board configured for UC SEND.
        tx.send_slots([i.to_bytes(4, "little") + bytes(range(4, 64)) for i in range(5)])
        return tx.statistics()
```

| FPGA role | GPU session | Board start hook called once per batch |
| --- | --- | --- |
| `receive` | `GpuSender(gpu, peer)` | Arm RX for count slots and return before GPU sends |
| `serve` | `GpuSender(gpu, peer, rpc=True)` | Arm RX and reply once to each request |
| `send` | `GpuReceiver(gpu, peer)` | Trigger count sends after GPU RX is armed |
| `rpc` | `GpuReceiver(gpu, peer, serve=True)` | Trigger requests serially and consume GPU replies |

For the last two roles call `rx.receive(count)` inside the context to
return raw received slots. A transmitting board must respect receiver
flow control. Keep real output actuation disabled during initial replay.

### Interpret timing

`completed` counts successful transport operations across batches.
`samples` and `statistics()` describe the latest batch with no discarded
warmup. `peer_samples` is only available for a managed GPU peer.
Each GPU records its own nominal nanoseconds with the device global timer.

- Sender start precedes WQE posting. End follows send completion or, in
  RPC mode, both send and response completions. One-way send completion
  cannot establish FPGA application receipt or absolute one-way latency.
- Receiver start follows completion observation. End includes copying,
  rearming where needed and optional dispatch and reply submission.
  The last reply also waits for send completion.
- Match submission and reception **gaps** by sequence number as in the
  [capture guide](EVALUATION.md). Never subtract unsynchronized GPU and
  board clocks. A GPU peer run measures no physical quantum feedback.

## Partner integration checklist

1. Pin controller firmware, transport SDK, CUDA-Q revision and handler names.
   Replay independently captured request and response pairs. Check lengths,
   padding, status mapping, byte order and timestamps.
2. Implement a controller-side replay adapter for `controller.Transport` if
   needed. For FPGA-initiated calls, separately replace the worker's host
   staging with native device RX/TX delivery. Document slot ownership,
   visibility fences, completion signaling and recovery after timeout.
3. Start with non-actuating echo. Compare identical traffic on both services
   with controller-side timestamps, recording missing and late responses.
   Verify firmware and deployed dependencies before claiming replacement.

### Optional adaptive routing and spike traces

Add `--adaptive` and/or `--trace` to the session command. The equivalent
Python options are `open_session(..., adaptive=True, trace=True)`.
Build both peers from the same revision. These options default to off.

The coordinator ranks already connected standby QPs by startup median,
then P99. After both peers have drained a task and confirmed its final
sequence, the coordinator evaluates the last two consecutive latency
windows across tasks. A shorter final window counts as one observation.
If both P99 values exceed 7,000 ns, the next task uses the next QP in
rank order and the old QP moves to the back. A change clears the history
and prevents further changes for three complete tasks. One candidate
keeps its route. Each task reports `selected_index`, `next_index`,
`slow_windows` and `cooldown_tasks` in adaptive mode.

The standby retains its own probe offset, producer and completion state.
A request is identified by the QP pair and sequence together. Neither
peer reconnects or repeats selection on a switch. The next task still
pays the usual kernel launch and 64 warm-ups. There is no switch inside
a task. Choose shorter tasks for earlier reaction and include command
overhead in comparisons. A timeout, identity mismatch or bad reply stops
the session without replay. This policy addresses sustained degradation
on a working link. It cannot recover an outstanding request after failure
or guarantee a faster path on a shared NIC.

Tracing retains the first 4,096 measured RTTs above 10 µs per task and
reports the excess in `trace.dropped`. Client timestamps use the steady
clock in nanoseconds. Send return includes the completion poll on each
16th request. CPU IDs bracket the exchange. Thread context switch deltas
span the time since trace initialization or the preceding recorded spike,
so a nonzero delta alone cannot locate a preemption inside an RPC.

After verification, the coordinator requests GPU samples by sequence.
`gpu_service_ns` runs from completion of the packed inbox read through
reply submission. `gpu_reply_interval_ns` and `gpu_interval_cycles` span
consecutive reply submissions. Their ratio times 1,000 estimates SM MHz
over that interval. The first interval starts at the final warm-up.
Host and GPU clocks are independent. Subtracting service duration from
RTT leaves multiple possible sources of delay including polling and
transport. Tracing adds clock reads, event accounting and 24 bytes per
measured request on both GPU and server host. Use untraced runs for
performance comparisons. The integration test sets `test_delay_us` to
hold off host polling after a send. Exclude injected tasks from latency
results.

### Comparing host receive polling on one QP

Rebuild both session binaries and use the matching coordinator. The
session output adds `above_50us` to every latency summary and
`max_poll_gap_ns` to each spike. The default client scans all 16 words
per attempt. Use `--hint-poll` to poll the first word and check the
deadline every 64 misses. A matching tag triggers a fresh complete
snapshot. All 16 tags and the RPC reply still have to match. An incomplete
snapshot triggers a deadline check before retrying.

For a paired comparison, keep adaptive routing off and alternate tasks
on the same connection. Repeat with `trace=True` in a separate session
for diagnostics. Both sessions pay the initial connection selection cost.

```python
with open_session(client, server, candidates=8) as (session, initialization):
    tasks = [
        session.run(2500000, hint_poll=hint)
        for hint in [False, True, True, False] * 2
    ]
```

`above_50us` counts RTTs strictly above 50,000 ns, including any spikes
beyond the trace cap. The largest gap between host checkpoints spans
send return, successive timeout checks and the final snapshot timestamp.
A large gap may include time off CPU or injected delay. A small gap means
the host kept checking during the wait. It does not measure NIC arrival
time or identify a particular network hop. Compare counts at equal sample
sizes and report individual task quantiles or their ranges. Averaging
task percentiles cannot recover the pooled percentile.

### Testing CPU placement without changing system settings

On the Linux client, run the sampler under the same NIC-local CPU mask
as the native peer. It reads procfs and sysfs outside the RPC loop.
Use the local topology to choose the mask. Each row shows the logical
CPU, fraction of non-idle ticks, maximum non-idle fraction across SMT
siblings, numbered interrupt count and softirq count during the sample.
Counts include other workloads. Check the interval again during the run.
An empty or unreadable interrupt table cannot establish a quiet CPU.

```bash
python -S -m benchmarks.fqlink.cpu --seconds 5
```

Choose two lightly loaded physical cores with contrasting interrupt
counts. Rebuild both peers. To alternate the launch mask and two pinned
CPUs on one connection, use the session command above with
`--tasks 2000000 2000000 2000000 --client-cpus -1 23 13`, replacing
the example CPU IDs with allowed local choices. The Python equivalent
is `session.run(2000000, client_cpu=23)`. Omit the CPU option to skip
placement instrumentation. Use `-1` for an instrumented control with
the original mask. Keep adaptive routing off for a fixed QP.

Only the client owner thread changes affinity. The peer rejects CPUs
outside its launch mask and verifies restoration before reporting success.
A failed task terminates the peer. Affinity cannot reserve a core or
prevent interrupts. The `client_cpu` record covers the native exchange,
including allocation and warm-ups through verification, before sorting.
It gives start and end CPU IDs, elapsed and thread CPU nanoseconds,
and voluntary and involuntary context switch counts. These totals cannot
identify the cause of an individual spike. No IRQ routing, scheduling
priority, kernel settings or other processes are changed.

### Sustained GPU-initiated measurement

On two eligible SM90 peers with the mlx5 build, select the local GPU
and NIC on each host. For example, use the following command with the
appropriate aliases, binaries, GPU indices and RoCE GID indices.

```bash
python -S -m benchmarks.fqlink.bench_rdma \
    --client node-a /home/user/fqlink-bin/peer mlx5_0 0 3 \
    --server node-b /home/user/fqlink-bin/peer mlx5_0 0 3 \
    --memory vram --benchmark bf_rpc --samples 10000000
```

Only the two-GPU `vram` / `bf_rpc` one-shot path accepts 100,001 through
10,000,000 samples. Its process timeout is 300 seconds. Per-operation
timeouts are unchanged. Each GPU runs one kernel for the entire exchange.
The client timestamps each RTT on the device. Each peer verifies slot
and completion counts, including the final partial batch. After the
exchange the client copies eight bytes per sample to the host and sorts
there. The long-run report contains exact nearest-rank task and
100,000-sample window percentiles and counts above 10 and 50 µs.
It omits per-handler medians and standard deviation. Smaller runs retain
their existing raw sample protocol. Coordinator timing includes setup,
transfer, reporting and shutdown. Compare separate routes with care.
