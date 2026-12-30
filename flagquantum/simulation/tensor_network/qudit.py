"""Integer-labelled product-space networks for exact local contractions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import torch

from flagquantum.core.ir.mixed import CHANNELS, MixedCircuitIR, MixedGate
from flagquantum.core.operators.local import Factor, as_local
from flagquantum.errors import CapabilityError

from ..mps.qudit import build_chain, sample_chain
from ..mps.qudit_adaptive import Truncation
from ..qudit import QuditCircuit
from ..qudit_density import _local_noise
from ..qudit_measurement import _matrix
from .models import TensorNetworkNode as Node
from .path_search import _contract_nodes_greedy


class ProductNetwork:
    """Positive labels denote ket edges, negative labels bra edges, zero the batch."""

    def __init__(
        self,
        ir: MixedCircuitIR,
        method: str,
        circuit: QuditCircuit | None,
        adaptive: Truncation | None = None,
    ) -> None:
        self.ir = ir
        self.b = ir.batch_size
        self.dims = ir.dimensions
        self.dtype = getattr(torch, ir.dtype)
        self.dry = circuit is None
        self.device = torch.device("meta") if circuit is None else circuit.device
        self.nodes: list[Node] = []
        self.double: list[Node] = []
        self.ends = list(range(1, len(self.dims) + 1))
        self.next_label = len(self.dims) + 1
        self.contraction_limit: int | None = None
        self.peak = 0
        self.bond = 0
        self.swaps = 0
        self.chain = None
        if method == "mps":
            chain = build_chain(ir, circuit, adaptive)
            self.peak = chain.peak_elements
            self.chain = chain
            self.bond = chain.max_bond
            self.swaps = chain.swaps
            for j, (site, t) in enumerate(zip(chain.sites, chain.order, strict=True)):
                labels = [0, self.next_label + j, self.ends[t], self.next_label + j + 1]
                if j == len(chain.sites) - 1:
                    site = site.squeeze(-1)
                    labels.pop()
                if j == 0:
                    site = site.squeeze(1)
                    labels.pop(1)
                self.nodes.append(Node(site, tuple(labels)))
            self.next_label += len(self.dims) + 1
        else:
            self._circuit(circuit)
        self.resident = sum(n.tensor.numel() for n in self.nodes + self.double)
        self.peak = max(self.peak, self.resident)

    def _circuit(self, circuit: QuditCircuit | None) -> None:
        ir = self.ir
        if ir.initial_state is None:
            for d, label in zip(self.dims, self.ends, strict=True):
                v = torch.zeros((self.b, d), dtype=self.dtype, device=self.device)
                v[:, 0] = 1
                self.nodes.append(Node(v, (0, label)))
        else:
            x = ir.initial_state.to(device=self.device, dtype=self.dtype)
            if ir.density_input:
                data = x.expand(self.b, -1, -1).reshape(self.b, *self.dims, *self.dims)
                self.double.append(
                    Node(data, (0, *self.ends, *(-i for i in self.ends)))
                )
            else:
                self.nodes.append(
                    Node(
                        x.expand(self.b, -1).reshape(self.b, *self.dims),
                        (0, *self.ends),
                    )
                )
        for gate in ir.instructions:
            if gate.name == "swap":
                a, b = gate.targets
                self.ends[a], self.ends[b] = self.ends[b], self.ends[a]
                continue
            sizes = tuple(self.dims[i] for i in gate.targets)
            width = math.prod(sizes)
            old = tuple(self.ends[i] for i in gate.targets)
            new = tuple(range(self.next_label, self.next_label + len(old)))
            self.next_label += len(old)
            for i, k in zip(gate.targets, new, strict=True):
                self.ends[i] = k
            labels = (*new, *old)
            if gate.name in CHANNELS:
                channel = self._channel(gate, width)
                self.double.append(
                    Node(
                        channel.reshape(self.b, *sizes, *sizes, *sizes, *sizes),
                        (0, *labels, *(-i for i in labels)),
                    )
                )
            else:
                if circuit is None:
                    matrix = torch.empty(
                        (self.b, width, width), device=self.device, dtype=self.dtype
                    )
                else:
                    eye = torch.eye(width, device=self.device, dtype=self.dtype)
                    matrix = circuit._apply(
                        gate, eye.expand(self.b, -1, -1).contiguous()
                    )
                self.nodes.append(
                    Node(matrix.reshape(self.b, *sizes, *sizes), (0, *labels))
                )

    def _channel(self, gate: MixedGate, d: int) -> torch.Tensor:
        """Local Choi tensor with axes (output,input,bra output,bra input)."""
        if self.dry:
            return torch.empty(
                (self.b, d, d, d, d), device=self.device, dtype=self.dtype
            )
        if gate.name == "kraus":
            ops = torch.stack(
                [
                    x.to(device=self.device, dtype=self.dtype)
                    for x in gate.params["operators"]
                ]
            )
            return torch.einsum("rij,rkl->ijkl", ops, ops.conj()).expand(
                self.b, -1, -1, -1, -1
            )
        basis = torch.eye(d, dtype=self.dtype, device=self.device).flatten()
        choi = (basis[:, None] * basis[None, :]).expand(self.b, -1, -1)
        return _local_noise(choi, (d, d), MixedGate(gate.name, (0,), gate.params))

    def contract(self, nodes: list[Node], outputs: tuple[int, ...]) -> torch.Tensor:
        if len(outputs) > 52:
            raise CapabilityError(
                "Too many open tensor axes. Request a smaller subsystem"
            )
        # Adaptive ranks can change the greedy path relative to the dry plan.
        if self.contraction_limit is not None:
            _, preview = _contract_nodes_greedy(
                nodes, outputs, dry_run=True, objective="treewidth"
            )
            size = sum(n.tensor.numel() for n in nodes) + sum(
                step.intermediate_size for step in preview
            )
            if size > self.contraction_limit:
                raise CapabilityError(
                    "Adaptive contraction exceeds the planned workspace"
                )
        value, steps = _contract_nodes_greedy(
            nodes, outputs, dry_run=self.dry, objective="treewidth"
        )
        if self.dry:
            # All live nodes plus all pair outputs bound the contraction storage.
            self.peak = max(
                self.peak,
                sum(n.tensor.numel() for n in nodes)
                + sum(s.intermediate_size for s in steps),
            )
            if self.peak * self.dtype.itemsize >= 2**63:
                raise CapabilityError("Tensor contraction exceeds addressable storage")
            return torch.empty(value.shape, dtype=self.dtype, device=self.device)
        assert isinstance(value, torch.Tensor)
        return value

    def state(self) -> torch.Tensor:
        if self.double:
            raise CapabilityError("A noisy tensor network has no statevector")
        return self.contract(self.nodes, (0, *self.ends)).reshape(self.b, -1)

    def _pair(
        self, keep: tuple[int, ...], factors: tuple[Factor, ...] = ()
    ) -> list[Node]:
        nodes = self.nodes + self.double
        nodes.extend(
            Node(n.tensor.conj(), tuple(-i for i in n.labels)) for n in self.nodes
        )
        ops = {f.target: f for f in factors}
        for j, (label, d) in enumerate(zip(self.ends, self.dims, strict=True)):
            if j in keep:
                continue
            if j in ops and not self.dry:
                value = _matrix(ops[j], d, self.dtype, self.device)
            else:
                value = torch.eye(d, dtype=self.dtype, device=self.device)
            nodes.append(Node(value, (-label, label)))
        return nodes

    def density(self, axes: tuple[int, ...]) -> torch.Tensor:
        ket = tuple(self.ends[j] for j in axes)
        width = math.prod(self.dims[i] for i in axes)
        return self.contract(self._pair(axes), (0, *ket, *(-i for i in ket))).reshape(
            self.b, width, width
        )

    def expectation(self, observable: Any) -> torch.Tensor:
        if isinstance(observable, torch.Tensor):
            nodes = self._pair(tuple(range(len(self.dims))))
            nodes.append(
                Node(
                    observable.to(device=self.device, dtype=self.dtype).reshape(
                        *self.dims, *self.dims
                    ),
                    (*(-i for i in self.ends), *self.ends),
                )
            )
            return self.contract(nodes, (0,)).real
        total = torch.zeros(self.b, device=self.device, dtype=self.dtype).real
        for term in as_local(observable).terms:
            value = self.contract(self._pair((), term.factors), (0,)).real
            if not self.dry:
                w = term.weight
                total = total + value * (
                    w.to(self.device) if isinstance(w, torch.Tensor) else w
                )
        return total

    def probabilities(
        self, axes: tuple[int, ...], prefix: Mapping[int, torch.Tensor] | None = None
    ) -> torch.Tensor:
        prefix = prefix or {}
        nodes = self._pair((*axes, *prefix))
        shot = self.next_label
        outputs = [0]
        if prefix:
            outputs.append(shot)
        for j, mask in prefix.items():
            label = self.ends[j]
            nodes.append(Node(mask, (0, shot, label, -label)))
        for j in axes:
            label = self.ends[j]
            out = self.next_label + 1 + j
            d = self.dims[j]
            copy = torch.diag_embed(torch.eye(d, device=self.device, dtype=self.dtype))
            nodes.append(Node(copy, (out, label, -label)))
            outputs.append(out)
        width = math.prod(self.dims[i] for i in axes)
        return (
            self.contract(nodes, tuple(outputs))
            .real.reshape(self.b, -1, width)
            .clamp_min(0)
        )

    @torch.no_grad()
    def sample(
        self, axes: tuple[int, ...], shots: int, seed: int | None
    ) -> torch.Tensor:
        generator = (
            None
            if self.dry or seed is None
            else torch.Generator(device=self.device).manual_seed(seed)
        )
        if self.chain is not None:
            if not self.dry:
                return sample_chain(self.chain, shots, generator)
            suffix = self.b * sum(t.size(1) ** 2 for t in self.chain.sites)
            branches = (
                self.b * shots * max(t.size(2) * t.size(3) for t in self.chain.sites)
            )
            self.peak = max(self.peak, suffix + branches + self.resident)
            return torch.empty(0, device=self.device)
        digits = torch.zeros(
            (self.b, shots, len(self.dims)), dtype=torch.long, device=self.device
        )
        prefix: dict[int, torch.Tensor] = {}
        for j in axes:
            p = self.probabilities((j,), prefix)
            d = self.dims[j]
            if self.dry:
                prefix[j] = torch.empty(
                    (self.b, shots, d, d), device=self.device, dtype=self.dtype
                )
                continue
            if prefix:
                draws = torch.multinomial(
                    p.reshape(-1, d), 1, generator=generator
                ).reshape(self.b, shots)
            else:
                draws = torch.multinomial(p[:, 0], shots, True, generator=generator)
            digits[:, :, j] = draws
            # Divide out the conditional mass to keep long prefixes normalized.
            weights = p.expand(-1, shots, -1).gather(2, draws.unsqueeze(-1))
            mask = torch.nn.functional.one_hot(draws, d) / weights
            prefix[j] = torch.diag_embed(mask.to(self.dtype))
        return digits
