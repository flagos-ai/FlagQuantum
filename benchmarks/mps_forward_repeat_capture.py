"""Collect four blocks of paired forward timings on one exclusive A800.

Run with CUDA_VISIBLE_DEVICES set to one physical GPU index. Each worker
imports its own checkout. The frozen workload and protocol come from the
checkout containing this runner. Audit with benchmarks.mps_forward_repeats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any


def _exclusive(index: str, pids: set[int]) -> None:
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            index,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=20,
    )
    if set(map(int, result.split())) != pids:
        raise RuntimeError("Exclusive GPU check failed")


def _receive(process: subprocess.Popen[str]) -> dict[str, Any]:
    if process.stdout is None:
        raise RuntimeError("Missing worker output")
    for line in process.stdout:
        if line.startswith("MPS:"):
            record = json.loads(line[4:])
            if not isinstance(record, dict):
                raise ValueError("Expected a worker record")
            return record
        print(line, end="", file=sys.stderr)
    raise RuntimeError(f"Worker exited with status {process.wait()}")


def _emit(**data: Any) -> None:
    print("MPS:" + json.dumps(data, allow_nan=False), flush=True)


def _source_hash(root: Path) -> str:
    h = hashlib.sha256()
    base = root / "flagquantum/simulation"
    for folder in ("mps", "kernels/triton/mps", "kernels/catalog"):
        files = sorted((base / folder).rglob("*.py"))
        if not files:
            raise ValueError(f"Missing {folder} sources")
        for file in files:
            h.update(file.relative_to(root).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def _worker(key: str, root: Path, dest: Path, *, pair_graph_projection: bool) -> None:
    # Load the implementation before adding the common benchmark modules.
    sys.path.insert(0, str(root))
    import flagquantum as fq
    from flagquantum.simulation.mps import run_mps

    if not Path(fq.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Imported the wrong FlagQuantum checkout")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from benchmarks.mps_forward_parity import gate_digest, stamp
    from benchmarks.mps_forward_repeats import CASES, site_digest, worker_flags
    from benchmarks.mps_frozen_inputs import frozen_gates

    torch.set_num_threads(1)
    os.environ.update(worker_flags(key, pair_graph_projection=pair_graph_projection))
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_name().startswith(
        "NVIDIA A800"
    ):
        raise RuntimeError("Expected one visible A800")
    torch.zeros(1, device=device)
    torch.cuda.synchronize()
    uuid = torch.cuda.get_device_properties(0).uuid
    if not uuid:
        raise RuntimeError("Expected device identifier")
    _emit(
        pid=os.getpid(),
        key=key,
        token=hashlib.sha256(str(uuid).encode()).hexdigest(),
        source_sha256=_source_hash(root),
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        flags={
            k: v
            for k, v in os.environ.items()
            if k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
        },
    )
    current = None
    cx = torch.eye(4, dtype=torch.complex64)[[0, 1, 3, 2]]
    with torch.no_grad():
        for line in sys.stdin:
            i = int(line)
            case = CASES[i]
            if current != i:
                gates = frozen_gates(case)
                digest = gate_digest(gates)
                circuit = fq.Circuit(case.wires, device=device, dtype=torch.complex64)
                for wires, gate in gates:
                    if len(wires) == 2 and torch.equal(gate, cx):
                        circuit.cx(*wires)
                    else:
                        circuit.any(
                            *wires, matrix=gate.to(device).contiguous(), name="prebuilt"
                        )
                current = i
            times = []
            peaks = []
            hashes = []
            for _ in range(2):
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                start = stamp()
                state = run_mps(circuit, max_bond=case.cap, device=device, cutoff=0.0)
                times.append(stamp() - start)
                peaks.append(torch.cuda.max_memory_allocated() - base)
                sites = [x[0].cpu().clone() for x in state.tensors]
                del state
                h = site_digest(sites)
                path = dest / f"{i}-{h}.pt"
                if not path.exists():
                    torch.save(sites, path)
                hashes.append(h)
            _emit(key=key, i=i, digest=digest, ms=times, peaks=peaks, hashes=hashes)


def collect(
    baseline: Path, candidate: Path, dest: Path, *, pair_graph_projection: bool = False
) -> None:
    from benchmarks.mps_forward_repeats import BLOCKS, CASES, KEYS, metadata

    index = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not index.isdecimal() or os.getenv("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
        raise ValueError(
            "Set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES to one physical index"
        )
    _exclusive(index, set())
    dest.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("FQ_MPS_", "FQ_TRITON_MPS_"))
    }
    with ExitStack() as stack:
        workers = {}
        for k, root in zip(KEYS, (baseline, candidate), strict=True):
            worker = stack.enter_context(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--worker-projection" if pair_graph_projection else "--worker",
                        k,
                        str(root.resolve()),
                        str(dest.resolve()),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    text=True,
                    env=env,
                )
            )
            if worker.stdin is None:
                raise RuntimeError("Missing worker input")
            stack.callback(worker.stdin.close)
            workers[k] = worker
        info = {k: _receive(p) for k, p in workers.items()}
        metadata(info, pair_graph_projection=pair_graph_projection)
        for k, root in zip(KEYS, (baseline, candidate), strict=True):
            if info[k]["source_sha256"] != _source_hash(root.resolve()):
                raise RuntimeError("Unexpected source digest")
        pids = {p.pid for p in workers.values()}
        _exclusive(index, pids)
        (dest / "meta.json").write_text(json.dumps(info))
        for b in range(BLOCKS):
            order = list(range(len(CASES)))
            if b >= 2:
                mid = len(order) // 2
                order = order[mid:] + order[:mid]
            if b % 2:
                order.reverse()
            for i in order:
                _exclusive(index, pids)
                rows = []
                for j in range(5):
                    for key in KEYS if (i + b + j) % 2 == 0 else reversed(KEYS):
                        p = workers[key]
                        if p.stdin is None:
                            raise RuntimeError("Missing worker input")
                        print(i, file=p.stdin, flush=True)
                        record = _receive(p)
                        if record["i"] != i or record["key"] != key:
                            raise RuntimeError("Out-of-order worker output")
                        rows.append(dict(block=b, j=j, **record))
                _exclusive(index, pids)
                (dest / f"{b}-{i}.json").write_text(json.dumps(rows, allow_nan=False))
                print(b, CASES[i].name, flush=True)


def main() -> None:
    if len(sys.argv) == 5 and sys.argv[1] in ("--worker", "--worker-projection"):
        _worker(
            sys.argv[2],
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            pair_graph_projection=sys.argv[1] == "--worker-projection",
        )
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair-graph-projection", action="store_true")
    args = parser.parse_args()
    collect(
        args.baseline,
        args.candidate,
        args.output,
        pair_graph_projection=args.pair_graph_projection,
    )


if __name__ == "__main__":
    main()
