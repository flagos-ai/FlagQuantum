"""Identify GPU to NIC paths for two explicitly selected FQLink peers."""

import argparse
import json
import re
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


def inspect(host: str, gpu: int, nic: str) -> dict[str, object]:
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
    return {"gpu": gpu, "nic": nic, "path": mapping[nic], "paths": mapping}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("client", "server"):
        parser.add_argument(
            "--" + role, required=True, nargs=3, metavar=("SSH", "GPU", "NIC")
        )
    peers = vars(parser.parse_args())
    print(
        json.dumps(
            {
                role: inspect(host, int(gpu), nic)
                for role, (host, gpu, nic) in peers.items()
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
