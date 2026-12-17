"""Inspect local RDMA ports without registering buffers or contacting a peer."""

import json
from dataclasses import asdict

from flagquantum.compute.fqlink.transport import rdma_ports

if __name__ == "__main__":
    print(
        json.dumps(
            {
                "ports": [asdict(port) for port in rdma_ports()],
                "peer_dma_verified": False,
                "rdma_backend_implemented": False,
            }
        )
    )
