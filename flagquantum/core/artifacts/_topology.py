"""Canonical fingerprints shared by routing and evidence verification."""

import hashlib
import json

PROJECTED_TOPOLOGY = "org.flagquantum.projected-topology-v1"


def topology_identity(
    qubit_count: int, edges: tuple[tuple[int, int], ...], *, directed: bool = False
) -> str:
    """Fingerprint ordered, validated topology data using the evidence encoding."""
    payload = {
        "n_wires": qubit_count,
        "directed_edges" if directed else "edges": edges,
        "direction_semantics": "directed_cx" if directed else "undirected",
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
