from __future__ import annotations

import argparse
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist

from flagquantum.circuit import Circuit
from flagquantum.runtime.executors.mps import reverse, reverse_tape
from flagquantum.runtime.executors.mps.records import (
    ReverseCheckpointBudget,
    _StaticTapeCache,
)
from flagquantum.runtime.executors.mps.reverse import (
    MPSReverseCheckpointPolicy,
    MPSReverseContractError,
    execute_torch_distributed_mps_reverse,
)
from flagquantum.runtime.executors.mps.reverse_transport import (
    receive_reverse_tensor,
    send_reverse_tensor,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("mismatch", "memory", "sequence", "timeout"), required=True
    )
    args = parser.parse_args()
    dist.init_process_group(
        "gloo", timeout=timedelta(seconds=2 if args.mode == "timeout" else 30)
    )
    rank = dist.get_rank()
    try:
        theta = torch.tensor(0.2, requires_grad=True)
        circuit = Circuit(4).ry(0, theta).rxx(0, 1, theta).rxx(1, 2, theta).ry(3, theta)
        if args.mode == "mismatch":
            try:
                execute_torch_distributed_mps_reverse(
                    circuit, tape_identity_override="altered" if rank == 0 else None
                )
            except MPSReverseContractError as error:
                assert "tape mismatch" in str(error)
            else:
                raise AssertionError("tape mismatch did not fail closed")
        elif args.mode == "memory":
            try:
                execute_torch_distributed_mps_reverse(
                    circuit,
                    checkpoint_policy=MPSReverseCheckpointPolicy(max_saved_bytes=1),
                )
            except MPSReverseContractError as error:
                assert "limit is 1" in str(error)
            else:
                raise AssertionError("oversized checkpoint did not fail closed")
            # The final rank alone exceeds its budget. All ranks must see
            # the first rejected prefix, even with another gate still ahead.
            repeated = Circuit(4).ry(0, theta).ry(3, theta).rx(3, theta).ry(3, theta)
            try:
                execute_torch_distributed_mps_reverse(
                    repeated,
                    dtype=torch.complex64,
                    checkpoint_policy=MPSReverseCheckpointPolicy(max_saved_bytes=16),
                )
            except MPSReverseContractError as error:
                assert "require 32 bytes, limit is 16" in str(error)
            else:
                raise AssertionError("batched checkpoint exceeded the per-rank limit")
            layer = Circuit(8)
            for wire in range(0, 8, 2):
                layer.rxx(wire, wire + 1, theta)
            # Each initial pair costs 32 operand bytes and 128 factorization
            # bytes. Preserve the first failed charge, not the layer total.
            try:
                execute_torch_distributed_mps_reverse(
                    layer,
                    dtype=torch.complex64,
                    checkpoint_policy=MPSReverseCheckpointPolicy(max_saved_bytes=128),
                )
            except MPSReverseContractError as error:
                assert "require 160 bytes, limit is 128" in str(error)
            else:
                raise AssertionError("two-site checkpoint exceeded its budget")

            checks = []
            original = ReverseCheckpointBudget._collective_max

            def track(budget: ReverseCheckpointBudget, count: int) -> int:
                checks.append(count)
                return original(budget, count)

            with (
                patch.object(ReverseCheckpointBudget, "_collective_max", track),
                patch.object(
                    reverse_tape,
                    "broadcast_reverse_record",
                    side_effect=AssertionError(
                        "thin QR must not broadcast dynamic metadata"
                    ),
                ),
            ):
                result = execute_torch_distributed_mps_reverse(
                    layer,
                    dtype=torch.complex64,
                    canonicalization_policy="full",
                )
            assert len(checks) == 2  # one disjoint layer and one full QR sweep
            assert checks[-1] == result.tape.saved_tensor_bytes
            assert len(result.tape.records) == 11
            result.backward()
            assert theta.grad is not None and torch.isfinite(theta.grad)

            # Multiple runs with different owners and changing bond dimensions.
            # A full sweep must still reserve separately after the preflight.
            layer.ry(0, theta)
            layer.rxx(3, 4, theta)
            layer.ry(4, theta)
            layer.rzz(4, 5, theta)
            cache = _StaticTapeCache()
            checks.clear()
            with patch.object(ReverseCheckpointBudget, "_collective_max", track):
                eager = execute_torch_distributed_mps_reverse(
                    layer, dtype=torch.complex64, canonicalization_policy="full"
                )
            assert len(checks) == 2 and checks[0] == 0
            checks.clear()
            with patch.object(ReverseCheckpointBudget, "_collective_max", track):
                planned = execute_torch_distributed_mps_reverse(
                    layer,
                    dtype=torch.complex64,
                    canonicalization_policy="full",
                    _tape_cache=cache,
                )
            assert len(checks) == 2 and checks[0] == 0
            assert planned.tape == eager.tape
            torch.testing.assert_close(planned.value, eager.value)

            def evaluate_capped(
                cutoff: float,
                save: bool,
                capped_cache: _StaticTapeCache | None,
            ) -> tuple[torch.Tensor, torch.Tensor, int]:
                theta.grad = None
                result = execute_torch_distributed_mps_reverse(
                    layer,
                    dtype=torch.complex64,
                    max_bond=1,
                    cutoff=cutoff,
                    gradient_policy="approximate",
                    gradient_tolerance=10.0,
                    checkpoint_policy=MPSReverseCheckpointPolicy(
                        save_two_site_factorizations=save
                    ),
                    canonicalization_policy="none",
                    _tape_cache=capped_cache,
                )
                result.backward()
                assert theta.grad is not None
                return result.value, theta.grad, result.tape.saved_tensor_bytes

            # A capped shape bound must not enable static split records.
            for cutoff, save in ((0.0, False), (0.01, False), (0.0, True)):
                capped_cache = _StaticTapeCache()

                checks.clear()
                with patch.object(ReverseCheckpointBudget, "_collective_max", track):
                    # A single rank declining the bound must restore layer
                    # checks on every peer, including direct calls.
                    with patch.object(
                        reverse, "prefer_ordered_cuda_layers", return_value=rank == 0
                    ):
                        baseline = evaluate_capped(cutoff, save, None)
                    assert len(checks) > 1
                    checks.clear()
                    direct = evaluate_capped(cutoff, save, None)
                    assert checks == [0]
                    torch.testing.assert_close(direct, baseline, rtol=0, atol=0)
                    checks.clear()
                    optimized = evaluate_capped(cutoff, save, capped_cache)
                assert checks == [0]
                assert not capped_cache.records
                torch.testing.assert_close(optimized, baseline, rtol=0, atol=0)

            # A rank-local overflow forces every rank back to ordered checks.
            asymmetric = Circuit(8)
            asymmetric.ry(0, theta)
            asymmetric.ry(1, theta)
            try:
                execute_torch_distributed_mps_reverse(
                    asymmetric,
                    dtype=torch.complex64,
                    max_bond=2,
                    gradient_policy="approximate",
                    _tape_cache=_StaticTapeCache(),
                    checkpoint_policy=MPSReverseCheckpointPolicy(max_saved_bytes=16),
                )
            except MPSReverseContractError as error:
                assert "require 32 bytes, limit is 16" in str(error)
            else:
                raise AssertionError("capped preflight did not fall back")
            try:
                execute_torch_distributed_mps_reverse(
                    asymmetric,
                    dtype=torch.complex64,
                    _tape_cache=cache,
                    checkpoint_policy=MPSReverseCheckpointPolicy(max_saved_bytes=16),
                )
            except MPSReverseContractError as error:
                assert "require 32 bytes, limit is 16" in str(error)
            else:
                raise AssertionError("preflight failed to preserve the first overflow")
        elif args.mode == "sequence":
            reference = torch.zeros(1, 1, 2, 1, dtype=torch.complex64)
            if rank == 0:
                send_reverse_tensor(reference, destination=1, sequence=41)
            else:
                try:
                    receive_reverse_tensor(reference, source=0, sequence=42)
                except MPSReverseContractError as error:
                    assert "peer 0" in str(error)
                    assert "expected 42" in str(error)
                    assert "received 41" in str(error)
                else:
                    raise AssertionError("P2P sequence mismatch did not fail closed")
            dist.barrier()
        else:
            # Keep the pair local. A boundary exchange can absorb the
            # delay before either peer enters the gradient collective.
            local = Circuit(4).ry(0, theta).rxx(0, 1, theta).ry(3, theta)
            result = execute_torch_distributed_mps_reverse(
                local, canonicalization_policy="none", reverse_delay_seconds=5.0
            )
            result.backward()
            raise AssertionError("collective timeout was not triggered")
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except RuntimeError:
                pass


if __name__ == "__main__":
    main()
