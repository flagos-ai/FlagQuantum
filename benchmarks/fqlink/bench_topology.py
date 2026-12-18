"""Identify GPU to NIC paths for two explicitly selected FQLink peers."""

import argparse
import json
import re
import shlex
import subprocess


def paths(matrix: str, gpu: int) -> dict[str, str]:
    """Join the selected nvidia-smi topology row with its NIC legend."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", matrix)
    names = dict(re.findall(r"^\s*(NIC\d+):\s+(\S+)", text, re.M))
    rows = [line.split() for line in text.splitlines() if line.strip()]
    header = next((row for row in rows if row[0] == "GPU0" and "NIC0" in row), [])
    data = next(
        (row[1:] for row in rows if row[0] == f"GPU{gpu}" and row != header), []
    )
    result = {}
    for index, label in enumerate(header):
        if re.fullmatch(r"NIC\d+", label):
            if label not in names or index >= len(data):
                raise ValueError("incomplete GPU to NIC topology")
            result[names[label]] = data[index]
    if not result:
        raise ValueError("missing GPU or NIC topology")
    return result


def read_costs(output: str) -> dict[str, float]:
    local, mapped, count = map(int, output.split())
    if min(local, mapped) <= 0 or count != 4096:
        raise ValueError("invalid dependent load measurement")
    return {"device": local / count, "mapped_host": mapped / count}


def inspect(
    host: str, gpu: int, nic: str, probe: str | None = None
) -> dict[str, object]:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", host) or gpu < 0:
        raise ValueError("expected an SSH alias and GPU index")
    matrix = subprocess.check_output(
        ["ssh", "-T", "-o", "BatchMode=yes", host, "nvidia-smi topo -m"],
        text=True,
        timeout=30,
    )
    mapping = paths(matrix, gpu)
    if nic not in mapping:
        raise ValueError("selected NIC missing from topology")
    report: dict[str, object] = {
        "gpu": gpu,
        "nic": nic,
        "path": mapping[nic],
        "paths": mapping,
    }
    if probe is not None:
        if not probe.startswith("/"):
            raise ValueError("expected absolute peer path")
        command = shlex.join(
            [
                "timeout",
                "20",
                "env",
                "CUDA_DEVICE_ORDER=PCI_BUS_ID",
                f"CUDA_VISIBLE_DEVICES={gpu}",
                probe,
                "pcie",
            ]
        )
        output = subprocess.check_output(
            ["ssh", "-T", "-o", "BatchMode=yes", host, command], text=True, timeout=40
        )
        report["mean_dependent_read_ns"] = read_costs(output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("client", "server"):
        parser.add_argument(
            "--" + role, required=True, nargs=3, metavar=("SSH", "GPU", "NIC")
        )
    parser.add_argument(
        "--probe",
        nargs=2,
        metavar=("CLIENT_BINARY", "SERVER_BINARY"),
        help="measure local and mapped host loads with both mlx5 peers",
    )
    args = parser.parse_args()
    probes = args.probe or (None, None)
    report = {}
    for role, values, probe in zip(
        ("client", "server"), (args.client, args.server), probes, strict=True
    ):
        host, gpu, nic = values
        report[role] = inspect(host, int(gpu), nic, probe)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
