"""Private Ascend FP32 sum-product BP with explicit native CPU OSD retry."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from flagquantum.errors import CapabilityError
from flagquantum.qec.decoders import _batch_bp as bp
from flagquantum.qec.decoders._ascend_osd import AscendOSD
from flagquantum.qec.decoders._realtime import RealtimeDecoder
from flagquantum.qec.decoders.belief_propagation import (
    _TANH_LIMIT,
    BeliefPropagationDecoder,
    _OSDOrder,
)

if TYPE_CHECKING:
    from flagquantum.qec.decoders._native_osd import Solver


def _device(index: int) -> torch.device:
    if type(index) is not int or index < 0:
        raise ValueError("expected nonnegative NPU index")
    try:
        plugin = importlib.import_module("torch_npu")
    except (ImportError, OSError, RuntimeError) as exc:
        raise CapabilityError(
            "Ascend requires a compatible torch_npu installation"
        ) from exc
    if not plugin.npu.is_available() or index >= plugin.npu.device_count():
        raise CapabilityError(f"Ascend npu:{index} is unavailable")
    return torch.device(f"npu:{index}")


def _exclusive_sum(x: Tensor) -> Tensor:
    """Exclude each edge without cancellation from subtracting a large term."""
    zero = torch.zeros_like(x[:, :, :1])
    left = torch.cat((zero, x[:, :, :-1]), dim=2).cumsum(2)
    right = torch.cat((x[:, :, 1:], zero), dim=2).flip((2,)).cumsum(2).flip((2,))
    return left + right


def _messages(x: Tensor, syndrome: Tensor, valid: Tensor) -> Tensor:
    """Padded check equations, with log-domain products and exact zero factors."""
    limit = 2 * math.atanh(_TANH_LIMIT)
    magnitude = x.abs().clamp(max=limit)
    # The direct expression retains small nonzero LLRs. The tail form
    # retains large ones for which tanh would round to one in FP32.
    log_tanh = torch.where(
        magnitude < 1,
        (magnitude * 0.5).tanh().clamp_min(1e-30).log(),
        (-2 * torch.sigmoid(-magnitude.clamp_min(1))).log1p(),
    )
    log_product = _exclusive_sum(torch.where(valid, log_tanh, 0.0))
    negative = (x < 0).float()
    odd = (negative.sum(2, keepdim=True) - negative + syndrome.unsqueeze(2)).remainder(
        2
    )
    gap = (-log_product.expm1()).clamp_min(1 - _TANH_LIMIT)
    llr = torch.log1p(log_product.exp()) - gap.log()
    return torch.where(valid & (log_product > -60), (1 - 2 * odd) * llr, 0.0)


@dataclass(frozen=True)
class AscendResult:
    predictions: NDArray[np.bool_]
    retried: NDArray[np.bool_]
    device: str
    refined: NDArray[np.bool_]
    posterior_bytes: int
    npu_osd_rows: int = 0


class _TensorLane:
    """Identical padded FP32 operations for host reference and Ascend execution."""

    def __init__(
        self, decoder: BeliefPropagationDecoder, device: torch.device, budget_bytes: int
    ):
        graph = decoder.factor_graph
        d = graph.num_detectors
        m = graph.num_mechanisms
        o = decoder.model.num_observables
        if not d or not m or not o or not decoder.osd:
            raise CapabilityError("expected detectors, mechanisms, observables and OSD")
        self.device = device
        self.decoder = decoder
        self.width = d
        self.outputs = o
        k = max(1, max(map(len, graph.checks)))
        degree = max(1, max(map(len, graph.columns)))
        labels: list[list[int]] = [[] for _ in range(o)]
        for i, e in enumerate(decoder.model.errors):
            for j in e.observables:
                labels[j].append(i)
        label_width = max(1, max(map(len, labels)))
        # Account for padded check and variable gathers before materializing them.
        per_row = 128 * d * k + 24 * m * degree + 16 * o * label_width
        self.capacity = budget_bytes // per_row
        if self.capacity < 1:
            raise CapabilityError("insufficient padded BP workspace")
        edges = np.full((d, k), m, dtype=np.int64)
        variables = np.full((m, degree), d * k, dtype=np.int64)
        positions = [0] * m
        for i, neighbors in enumerate(graph.checks):
            for j, v in enumerate(neighbors):
                edges[i, j] = v
                variables[v, positions[v]] = i * k + j
                positions[v] += 1
        observable = np.full((o, label_width), m, dtype=np.int64)
        for j, values in enumerate(labels):
            observable[j, : len(values)] = values
        self.edges = torch.from_numpy(edges.flatten()).to(device)
        self.columns = torch.from_numpy(variables.flatten()).to(device)
        self.logical = torch.from_numpy(observable.flatten()).to(device)
        self.valid = torch.from_numpy(edges != m).to(device).unsqueeze(0)
        self.prior = torch.tensor(graph.priors, dtype=torch.float32, device=device)
        self.m = m

    def _gather(self, x: Tensor, index: Tensor, width: int) -> Tensor:
        padded = torch.cat((x, x.new_zeros((len(x), 1))), dim=1)
        return padded.index_select(1, index).reshape(len(x), width, -1)

    def run(self, rows: Tensor) -> tuple[Tensor, Tensor]:
        prediction, active, _ = self.run_with_posteriors(rows)
        return prediction, active

    def run_with_posteriors(self, rows: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Final totals are usable only on rows that never converged."""
        syndrome = rows.float()
        totals = self.prior.expand(len(rows), -1)
        selected = (totals < 0).float()
        outgoing = syndrome.new_zeros((len(rows), self.width, self.valid.size(2)))
        active = rows.new_ones((len(rows), 1))
        for step in range(self.decoder.max_iterations + 1):
            parity = self._gather(selected, self.edges, self.width).sum(2).remainder(2)
            active = active & (parity != syndrome).any(1, keepdim=True)
            if step == self.decoder.max_iterations:
                break
            incoming = _messages(outgoing, syndrome, self.valid)
            totals = self.prior + self._gather(
                incoming.flatten(1), self.columns, self.m
            ).sum(2)
            selected = torch.where(active, (totals < 0).float(), selected)
            outgoing = self._gather(totals, self.edges, self.width) - incoming
        prediction = (
            self._gather(selected, self.logical, self.outputs)
            .sum(2)
            .remainder(2)
            .bool()
        )
        return prediction, active.flatten(), totals


class AscendDecoder:
    """Execute fixed BP rounds on NPU with native CPU OSD.

    With native_osd=True, unresolved rows stay on NPU for elimination.
    By default their final FP32 beliefs transfer to CPU. Near-zero LLRs and
    close ranks touching a flipped bit trigger CPU FP64 replay. This guard
    is heuristic. Set reuse_posteriors=False for full CPU retry of every
    unresolved row. retried marks unresolved rows, refined marks CPU BP.

    Inputs and results are host bool matrices. The device is required, with
    no implicit full-batch CPU substitution when torch_npu is unavailable.
    """

    def __init__(
        self,
        decoder: BeliefPropagationDecoder,
        *,
        index: int = 0,
        budget_bytes: int = 256 << 20,
        reuse_posteriors: bool = True,
        native_osd: bool = False,
        osd_order: _OSDOrder = "most_reliable_first",
    ):
        if not isinstance(reuse_posteriors, bool):
            raise TypeError("reuse_posteriors must be boolean")
        if not isinstance(native_osd, bool):
            raise TypeError("native_osd must be boolean")
        if native_osd and not reuse_posteriors:
            raise ValueError("native_osd requires posterior reuse")
        if osd_order not in ("most_reliable_first", "least_reliable_first"):
            raise ValueError("unknown OSD pivot order")
        self._lane = _TensorLane(decoder, _device(index), budget_bytes)
        self._retry = _retry_engine(decoder, osd_order)
        self._solver = (
            _reuse_solver(decoder, osd_order)
            if reuse_posteriors and not native_osd
            else None
        )
        self._native = (
            AscendOSD(
                decoder,
                self._lane.device,
                min(self._lane.capacity, 256),
                osd_order=osd_order,
            )
            if native_osd
            else None
        )

    def decode(self, rows: NDArray[np.bool_]) -> AscendResult:
        return _decode(self._lane, self._retry, rows, self._solver, self._native)


def _reuse_solver(
    decoder: BeliefPropagationDecoder,
    osd_order: _OSDOrder = "most_reliable_first",
) -> Solver:
    from flagquantum.qec.decoders._native_osd import Solver

    graph = decoder.factor_graph
    return Solver(
        graph.num_detectors,
        decoder.model.num_observables,
        graph.columns,
        [e.observables for e in decoder.model.errors],
        osd_order == "least_reliable_first",
    )


def _retry_engine(
    decoder: BeliefPropagationDecoder,
    osd_order: _OSDOrder = "most_reliable_first",
) -> RealtimeDecoder:
    plan = bp.prepare_bp(
        decoder.model,
        max_iterations=decoder.max_iterations,
        osd_order=osd_order,
    )
    return RealtimeDecoder(plan, batch=256)


def _decode(
    lane: _TensorLane,
    retry: RealtimeDecoder,
    rows: NDArray[np.bool_],
    solver: Solver | None = None,
    native: AscendOSD | None = None,
) -> AscendResult:
    if (
        not isinstance(rows, np.ndarray)
        or rows.dtype != np.bool_
        or rows.ndim != 2
        or rows.shape[1] != lane.width
        or not rows.flags.c_contiguous
    ):
        raise ValueError("expected contiguous bool shots by detectors")
    out = np.empty((len(rows), lane.outputs), dtype=bool)
    failed = np.empty(len(rows), dtype=bool)
    refined = np.zeros(len(rows), dtype=bool)
    payload = 0
    for start in range(0, len(rows), lane.capacity):
        span = slice(start, start + lane.capacity)
        bits = torch.from_numpy(rows[span]).to(lane.device)
        pred, active, totals = lane.run_with_posteriors(bits)
        out[span] = pred.cpu().numpy()
        failed[span] = active.cpu().numpy()
        if solver is None and native is None:
            refined[span] = failed[span]
            continue
        local = np.flatnonzero(failed[span])
        for offset in range(0, len(local), retry.batch):
            group = local[offset : offset + retry.batch]
            indices = torch.from_numpy(group).to(lane.device)
            selected = totals.index_select(0, indices)
            part = group + start
            if native is not None:
                out[part], refined[part] = native.solve(
                    selected, bits.index_select(0, indices)
                )
                continue
            assert solver is not None
            beliefs = selected.cpu().numpy()
            payload += beliefs.nbytes
            values, status, _ = solver.batch(rows[part], beliefs, 1, guard=True)
            out[part] = values
            # Retry ambiguous and invalid candidates before publishing.
            refined[part] = status != 0
    ids = np.flatnonzero(refined)
    for i in range(0, len(ids), retry.batch):
        part = ids[i : i + retry.batch]
        corrected = np.empty((len(part), lane.outputs), bool)
        retry.serve(rows[part], corrected, 0, route="cpu")
        out[part] = corrected
    return AscendResult(
        out,
        failed,
        str(lane.device),
        refined,
        payload,
        int(failed.sum()) if native is not None else 0,
    )
