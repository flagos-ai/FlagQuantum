# Evaluate FQLink from source

The long-term target is controller → GPU handler → controller feedback.
This preview lets reviewers check service behavior on a CPU and separately
inspect arrival gaps on an existing GPU → FPGA link. Neither check requires
a QPU, changes FPGA firmware or configures a NIC.

## 1. Verify the local service

Use a fresh checkout of the PR head on macOS or Linux, Python 3.10–3.12
and a C++17 compiler available as `c++`. Run from the repository root.
No package installation, GPU, CUDA-Q or network is needed after checkout.

```bash
git rev-parse HEAD
python3 -V
c++ --version
python3 -S -m examples.fqlink.echo &&
python3 -S -m examples.fqlink.fpga_emulator &&
python3 -S -m examples.fqlink.feedback
```

Expect exit zero and the following output.

```text
b'hello'
verified 4 simulated FPGA requests
round=0 state=0
round=1 state=0
round=2 state=0
```

The software controller exchanges slots with a native worker. The FPGA
example exercises the protocol in software. Local turnaround includes
process notifications and cannot establish hardware latency. For import
errors check the working directory and interpreter. For compiler errors
check the C++17 toolchain and write/execute permissions in the temporary
directory.

## 2. Check the optional offline analysis with synthetic data

Only Python is needed. From the same checkout, use a fresh temporary
directory to keep the synthetic CSVs separate from hardware captures.

```bash
sample=$(mktemp -d) || exit 1
printf 'seq,fpga_rx_ns,ok\n0,10000,1\n1,20000,1\n2,830000,1\n3,840000,1\n4,920000,1\n' > "$sample/rx.csv"
printf 'seq,gpu_submit_ns\n0,99000000\n1,99010000\n2,99820000\n3,99830000\n4,99840000\n' > "$sample/tx.csv"
python3 -S benchmarks/fqlink/bench_oneway.py "$sample/rx.csv" --expected 5
python3 -S benchmarks/fqlink/bench_oneway.py "$sample/rx.csv" --expected 5 --tx "$sample/tx.csv"
```

Both runs should report five received, zero missing, four intervals and
a maximum FPGA gap of 810000 ns. With TX, the gap ending at sequence 2
is long at both ends and the one ending at 4 is long only at RX.
The default 50000 ns threshold is a diagnostic filter for event categories.
It imposes no acceptance deadline.

## 3. Optional capture on an existing one-way link

Keep the working sender and FPGA receiver. The [offline tool](../../../benchmarks/fqlink/bench_oneway.py)
reads exported CSVs. It sends no packets. The separate two-host RDMA
benchmark expects a compatible peer and cannot drive an arbitrary FPGA.

- Use one run per file, with post-warmup sequence numbers starting at 0.
  Preserve capture order and gaps. Pass the actual transmitted count as
  `--expected`. Record target cadence, skipped sends and capture overflows separately.
- Supply `seq,fpga_rx_ns` at one fixed receive boundary. Optionally include
  `ok` for payload checks (1 passed, 0 failed, blank or absent unchecked).
  Unwrap counters before converting to integer nanoseconds. Use the same
  clock within each log. Equal timestamps are allowed.
- Optionally add `--tx` with `seq,gpu_submit_ns` covering every received
  sequence. Note where submission is timestamped. Only consecutive sequence
  pairs contribute to the nearest-rank percentiles. Memory scales with
  distinct interval values. The event list retains up to 20 threshold
  crossings ranked by RX gap.
- Exit 0 means complete sequence coverage with no reported check failures.
  Inspect `unchecked` before claiming payload integrity. Exit 1 reports
  missing records, failed checks or no usable adjacent pair. Exit 2
  indicates invalid input, including duplicate or reordered sequences,
  decreasing timestamps or unmatched RX records in paired mode.

Return the commit, commands, JSON, payload size, cadence, duration, queue
depth, sender mode, timestamp boundaries, clock frequencies and overflow
counts. Omit credentials, device identifiers and payloads.

**Interpretation.** Local gaps show pacing. Paired gaps can help locate
a stall but cannot identify its cause. Absolute one-way latency needs
calibrated clocks and uncertainty bounds. Round-trip latency needs a
return path. Neither a GPU-to-GPU benchmark nor one-way capture validates
FPGA feedback, QPU control, NVQLink compatibility or a 3 µs deadline.

See the [developer guide](README.md) for optional CUDA, two-host RDMA and
CUDA-Q host echo experiments. Those require separate environments.

## 4. Optional online test with two GPUs

Follow the [GPU endpoint guide](README.md#gpu-endpoints-for-application-data)
to send application slots or request GPU replies. Use the offline steps above
for receivers without a matching RoCEv2 UC or RC SEND/RECV interface. The hardware tests
use two GPUs and leave physical FPGA compatibility unverified.
