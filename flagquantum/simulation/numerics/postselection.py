"""Execute native unitary blocks conditioned on the leading qubit returning zero."""

from __future__ import annotations

import torch

from flagquantum.core.ir.circuit import CircuitIR
from flagquantum.errors import ExecutionError
from flagquantum.simulation.gate_matrix import gate_matrix
from flagquantum.simulation.mps.state import MPSState
from flagquantum.simulation.statevector.operations import _apply_matrix
from flagquantum.simulation.tensor_network.models import TensorNetworkNode
from flagquantum.simulation.tensor_network.path_search import _contract_nodes_greedy


def _check(probability: torch.Tensor) -> None:
    if not torch.isfinite(probability).all() or (probability <= 0).any():
        raise ExecutionError("selected zero branch has zero or nonfinite norm")


def project_dense(
    state: torch.Tensor, ir: CircuitIR, *, network: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one block to a normalized batch and return its conditional state and mass."""
    gates = [
        (i.wires, gate_matrix(i, bsz=1, dtype=state.dtype, device=state.device))
        for i in ir.instructions
    ]
    batch = state.shape[0]
    if network:
        # Close both ancilla ends. The output boundary alone carries to the next block.
        labels = list(range(ir.n_wires))
        nodes = [
            TensorNetworkNode(
                state.reshape(batch, *([2] * (ir.n_wires - 1))),
                tuple([ir.n_wires] + labels[1:]),
            )
        ]
        zero = state.new_tensor([1.0, 0.0])
        nodes.append(TensorNetworkNode(zero, (0,)))
        start = ir.n_wires + 1
        for wires, matrix in gates:
            outgoing = tuple(range(start, start + len(wires)))
            incoming = tuple(labels[q] for q in wires)
            nodes.append(
                TensorNetworkNode(
                    matrix.reshape((2,) * (2 * len(wires))), outgoing + incoming
                )
            )
            for wire, label in zip(wires, outgoing, strict=True):
                labels[wire] = label
            start += len(wires)
        nodes.append(TensorNetworkNode(zero, (labels[0],)))
        contracted, _ = _contract_nodes_greedy(nodes, (ir.n_wires, *labels[1:]))
        branch = contracted.reshape_as(state)
    else:
        work = torch.cat((state, torch.zeros_like(state)), dim=1)
        for wires, matrix in gates:
            work = _apply_matrix(work, matrix, wires, ir.n_wires)
        branch = work[:, : state.shape[1]]
    probability = branch.abs().square().sum(-1)
    _check(probability)
    return branch / probability.sqrt()[:, None], probability


def project_mps(state: MPSState, ir: CircuitIR) -> tuple[MPSState, torch.Tensor]:
    """Attach a product ancilla, execute native gates and close its zero leg."""
    prefix = MPSState.zero(1, bsz=state.bsz, device=state.device, dtype=state.dtype)
    joint = MPSState([*prefix.tensors, *state.tensors], config=state.config)
    for instruction in ir.instructions:
        joint.apply_instruction(instruction)
    first = joint.tensors[0][:, :, 0, :]
    head = torch.einsum("bli,bipr->blpr", first, joint.tensors[1])
    branch = MPSState([head, *joint.tensors[2:]], config=state.config)
    probability = branch.state_norm().reshape(-1)
    _check(probability)
    branch.tensors[0] = head / probability.sqrt()[:, None, None, None]
    return branch, probability


def project_density(
    state: torch.Tensor, ir: CircuitIR
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a fresh leading ancilla with native gate/channel evolution and select 0."""
    from flagquantum.simulation.density_matrix.torch.evolution import _execute_density

    size = state.size(-1)
    joint = torch.nn.functional.pad(state, (0, size, 0, size))
    branch = _execute_density(ir, joint)[:, :size, :size]
    probability = branch.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    _check(probability)
    return branch / probability[:, None, None], probability
