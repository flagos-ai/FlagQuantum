"""Extract the first nine connected wires from the pinned IBM snapshot."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/Qiskit/qiskit-ibm-runtime/0.49.0/qiskit_ibm_runtime/fake_provider/backends/pittsburgh/props_pittsburgh.json"
SHA256 = "72b986fb8df2342ab69a38adc7709e2e021b73510496b6321097230e3e801b9c"


def extract(raw: bytes) -> dict[str, object]:
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected source snapshot checksum")
    data = json.loads(raw)
    gates = {
        (g["gate"], tuple(g["qubits"])): {
            p["name"]: p["value"] for p in g["parameters"]
        }
        for g in data["gates"]
    }
    rows = []
    for i, params in enumerate(data["qubits"][:9]):
        q = {(p["name"], p["unit"]): p["value"] for p in params}
        rows.append(
            dict(
                wire=i,
                t1_us=q["T1", "us"],
                t2_us=q["T2", "us"],
                readout_ns=q["readout_length", "ns"],
                readout_error=q["readout_error", ""],
                sx_error=gates["sx", (i,)]["gate_error"],
            )
        )
    return dict(
        device=data["backend_name"],
        date=data["last_update_date"],
        source=SOURCE,
        sha256=SHA256,
        qubits=rows,
        cz=[
            dict(pair=[i, i + 1], error=gates["cz", (i, i + 1)]["gate_error"])
            for i in range(8)
        ],
    )


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1]).read_bytes()), indent=2))
