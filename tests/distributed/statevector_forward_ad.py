"""Torchrun differential for sharded statevector forward AD."""

from __future__ import annotations

import argparse
import json
import os

import torch
import torch.distributed as dist

import flagquantum as fq
from flagquantum.runtime.executors.statevector.reverse import (
    StatevectorCheckpointPolicy,
    execute_torch_distributed_statevector_reverse,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    parser.add_argument("--owners", action="store_true")
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument("--store-file")
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cpu")
    if args.backend == "nccl":
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    if world > 1:
        if args.store_file is None:
            dist.init_process_group(args.backend)
        else:
            rank = int(os.environ["RANK"])
            store = dist.FileStore(args.store_file, world)
            dist.init_process_group(
                args.backend,
                store=store,
                rank=rank,
                world_size=world,
            )
    try:
        n_wires = max(4, world.bit_length() + 1)
        parameters = torch.tensor((0.23, -0.37), dtype=torch.float64, device=device)
        tangent = torch.tensor((0.41, -0.29), dtype=torch.float64, device=device)

        def circuit(values: torch.Tensor) -> fq.Circuit:
            circuit = (
                fq.Circuit(n_wires, device=device, dtype=torch.complex128)
                .h(0)
                .ry(n_wires - 1, values[0])
                .rxx(0, n_wires - 1, values[1])
                .rz(1, values[0])
                .cx(0, 1)
            )
            for wire in range(n_wires):
                circuit.ry(wire, values[0])
                circuit.rx(wire, values[1])
            circuit.cx(1, n_wires - 1).cx(0, 1)
            if world >= 4:
                circuit.ry(1, values[0]).rzz(0, 1, values[1])
            if world >= 8:
                circuit.crz(2, n_wires - 1, values[0]).rxx(1, 2, values[1])
            return circuit

        observable_terms = (
            (0.7, (n_wires - 1,)),
            (-0.3, (0, n_wires - 1)),
            (0.2, (1,)),
        )

        def dense_expectation(values: torch.Tensor) -> torch.Tensor:
            prepared = circuit(values)
            return (
                0.7 * prepared.expectation_z(n_wires - 1)
                - 0.3 * prepared.expectation_ps(z=(0, n_wires - 1))
                + 0.2 * prepared.expectation_z(1)
            ).reshape(())

        owners = tuple(index % world for index in range(2)) if args.owners else None

        def distributed_expectation(values: torch.Tensor) -> torch.Tensor:
            return execute_torch_distributed_statevector_reverse(
                circuit(values),
                observable_terms=observable_terms,
                checkpoint_policy=StatevectorCheckpointPolicy(
                    strategy="interval",
                    interval=args.interval,
                ),
                device=device,
                owners=owners,
            ).value

        dense_primal, dense_tangent = torch.func.jvp(
            dense_expectation, (parameters,), (tangent,)
        )
        primal, actual_tangent = torch.func.jvp(
            distributed_expectation, (parameters,), (tangent,)
        )
        torch.testing.assert_close(primal, dense_primal, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(
            actual_tangent, dense_tangent, atol=1e-10, rtol=1e-10
        )
        print(
            json.dumps(
                {
                    "backend": args.backend,
                    "rank": dist.get_rank() if dist.is_initialized() else 0,
                    "world_size": world,
                    "owners": owners,
                    "primal": float(primal.detach().cpu()),
                    "tangent": float(actual_tangent.detach().cpu()),
                    "tangent_matches_dense": True,
                },
                sort_keys=True,
            ),
            flush=True,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
