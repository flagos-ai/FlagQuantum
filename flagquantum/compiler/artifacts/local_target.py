"""Bound target compilation with FlagQuantum routing and synthesis primitives."""

from __future__ import annotations

from cmath import phase
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cached_property, lru_cache, partialmethod
from importlib.util import find_spec
from math import fsum, isfinite, pi, remainder, tau

from ...core.ir.circuit import CircuitIR, Instruction
from ..lowering.basis_translation import translate
from ..lowering.operand_semantics import _reverse_cx_native_word
from ..optimization._cz_blocks import (
    _MAX_BLOCK_OPERATIONS,
    _collect_blocks,
    _equivalence_witness,
    _numeric_matrix,
    _product,
)
from ..optimization.canonicalization import merge_self_inverse
from ..optimization.inverse_cancellation import merge_inverse_pairs
from ..optimization.one_qubit_optimization import _instruction_matrix, _run_product
from ..optimization.one_qubit_synthesis import _is_unitary as local_unitary
from ..optimization.one_qubit_synthesis import (
    synthesize_one_qubit,
    synthesize_one_qubit_matrix,
)
from ..optimization.two_qubit_optimization import _instruction_matrix as _pair_matrix
from ..optimization.two_qubit_synthesis import (
    _FIXED_PULSES,
    _FUSED_PRODUCT,
    _device_cx_word,
    _pulse_factors,
    synthesize_two_qubit,
)
from ..optimization.two_qubit_synthesis import _is_unitary as pair_unitary
from ..topology.coupling import CouplingMap
from ..topology.layout import remove_layout_restore
from ..topology.layout_planning import plan_dense_layout
from ..topology.link_error_rates import LinkErrorRates
from ..topology.routing import route_to_topology
from .upstream_static_compilation import (
    _DEVICE_GATE,
    _DEVICE_OPCODE,
    _UNITARY_PARAMETER_NAMES,
    _FeedbackInputOperation,
    _FeedbackInputWord,
    _FeedbackWord,
    _MatrixValues,
    _NativeBranchTrace,
    _restore_word_with_phase,
    _upstream_gate_operands,
)

_TAGS = {name: tag for tag, name in _DEVICE_OPCODE.items()}


def _local_phase(op: Instruction, leaves: tuple[Instruction, ...]) -> float:
    """Recover the scalar discarded by Euler synthesis, including matrix inputs."""
    source = _instruction_matrix(op)
    factors = _pulse_factors(leaves)
    if (
        source is not None
        and factors is not None
        and find_spec("flagquantum.compiler._rust") is not None
    ):
        from .._rust import local_witness

        witness = local_witness(source, factors, _FUSED_PRODUCT)
        if witness is not None:
            return phase(witness[0])
    result = _run_product(list(leaves))
    if source is None or result is None:
        raise ValueError(f"cannot verify local synthesis for {op.name}")
    i, j = max(
        ((i, j) for i in range(2) for j in range(2)),
        key=lambda ij: abs(result[ij[0]][ij[1]]),
    )
    ratio = source[i][j] / result[i][j]
    if abs(abs(ratio) - 1) > 1e-11 or any(
        abs(x - ratio * y) > 1e-11
        for a, b in zip(source, result, strict=True)
        for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("local synthesis changed the operator")
    return phase(ratio)


def _reverse_repeated_products(word: _Word) -> _Word | None:
    """Orient repeated symmetric interactions for a different CX expansion."""
    counts: dict[tuple[int, ...], int] = {}
    for name, wires, _ in word:
        if name in {"rxx", "ryy"}:
            pair = tuple(sorted(wires))
            counts[pair] = counts.get(pair, 0) + 1
    if max(counts.values(), default=0) < 2:
        return None
    return tuple(
        (name, wires[::-1], angles)
        if name in {"rxx", "ryy"} and counts[tuple(sorted(wires))] > 1
        else (name, wires, angles)
        for name, wires, angles in word
    )


def _packed_cost(
    word: bytes, width: int, *, scalar: float | None = None
) -> tuple[int, int, int]:
    from .._rust import packed_cost

    extra = None if scalar is None else (2 if remainder(scalar, tau) else 0)
    return packed_cost(word, width, extra)


def _verified_named_word(
    width: int,
    receipt: object,
    bound: list[Instruction],
    schemas: dict[str, tuple[str, ...]],
    products: list[_Block] | None = None,
) -> CircuitIR | None:
    """Replay consolidation before trusting a saved decomposition.

    Serialized metadata can be stale or edited. Require an exact match of
    the entire ordered output, including untouched instructions and phase.
    """
    from .._rust import targetless_blocks

    if not isinstance(receipt, (list, tuple)):
        return None
    if not len(bound) <= len(receipt) <= 32 * len(bound):
        return None
    word = []
    for entry in receipt:
        if not isinstance(entry, (tuple, list)) or len(entry) != 3:
            return None
        name, wires, angles = entry
        if (
            type(name) is not str
            or name not in schemas
            or not isinstance(wires, (list, tuple))
            or len(wires) not in (1, 2)
            or any(type(q) is not int or not 0 <= q < width for q in wires)
            or not isinstance(angles, (tuple, list))
            or len(angles) != len(schemas[name])
            or any(type(v) is not float or not isfinite(v) for v in angles)
        ):
            return None
        word.append((name, tuple(wires), tuple(angles)))
    blocks = targetless_blocks(width, word)
    if not blocks:
        return None
    projected: list[tuple | None] = list(word)
    for a, b, members, matrix in blocks:
        anchor = next(i for i in reversed(members) if len(word[i][1]) == 2)
        for i in members:
            projected[i] = None
        projected[anchor] = ("unitary", (a, b), matrix)
    actual = [
        (
            op.name,
            op.wires,
            op.matrix if op.matrix is not None else tuple(op.params.values()),
        )
        for op in bound
    ]
    if actual != [entry for entry in projected if entry is not None]:
        return None
    if products is not None:
        products.extend(blocks)
    return CircuitIR(
        width,
        tuple(
            Instruction(name, wires, dict(zip(schemas[name], angles, strict=True)))
            for name, wires, angles in word
        ),
    )


_Operand = tuple[str, tuple[int, ...], tuple[float, ...]]
_Word = tuple[_Operand, ...]
_PackedRoute = tuple[bytes, list[int], float]
_Block = tuple[int, int, list[int], _MatrixValues]


def _pulse_witness(
    matrix: _MatrixValues, leaves: tuple[Instruction, ...], pair: tuple[int, int]
) -> tuple[complex, float] | None:
    """Recover the scalar after lowering, retaining the general IR fallback."""
    factors = _pulse_factors(leaves)
    if factors is not None and find_spec("flagquantum.compiler._rust") is not None:
        from .._rust import pulse_witness

        return pulse_witness(matrix, pair, factors, _FUSED_PRODUCT)
    product = _product(leaves, pair, matrix_reader=_numeric_matrix)
    return None if product is None else _equivalence_witness(matrix, product)


def _shorter_pulses(
    matrix: _MatrixValues, pair: tuple[int, int], count: int
) -> tuple[tuple[Instruction, ...], float] | None:
    """Accept only a verified reduction in the number of entanglers."""
    leaves = synthesize_two_qubit(
        matrix, qubits=pair, entangler="cx", z_rotation="rz", pulse_opcode="sx"
    )
    if leaves is None or sum(op.name == "cx" for op in leaves) >= count:
        return None
    witness = _pulse_witness(matrix, leaves, pair)
    if witness is None or witness[1] > 1e-13:
        return None
    return leaves, phase(witness[0])


@lru_cache(maxsize=64)
def _replay_source(width: int, word: _Word) -> tuple[_Word, _Word] | None:
    """Cache only immutable operands. Never cache a mutable user IR."""
    from ..optimization.local_reduction import reduce_bound_source

    source = CircuitIR(
        width,
        tuple(
            Instruction(name, wires, {"theta": angles[0]} if angles else {})
            for name, wires, angles in word
        ),
    )
    reduced = reduce_bound_source(source, compact=True)
    if reduced is None or any(op.matrix is not None or op.metadata for op in reduced):
        return None
    direct = merge_inverse_pairs(merge_self_inverse(source))
    return _operands(reduced), _operands(direct)


def _operands(ir: CircuitIR) -> _Word:
    return tuple((op.name, op.wires, tuple(op.params.values())) for op in ir)


def _direct_candidate(
    receipt: object,
    reference: CircuitIR,
    *,
    immutable: bool = False,
    expected: _Word | None = None,
) -> _Word | None:
    """Verify the complete reduction against the current named program."""
    from ..optimization.local_reduction import _DIRECT_GATES, _SOURCE_LIMIT

    if not isinstance(receipt, (list, tuple)) or not 0 < len(receipt) <= _SOURCE_LIMIT:
        return None
    if immutable or _immutable_record(receipt):
        from .._rust import source_candidate_indices

        if expected is None:
            expected = _operands(reference)
        try:
            indices = source_candidate_indices(reference.n_wires, receipt, expected)
        except (OverflowError, UnicodeError):
            # Invalid wire numbers and unencodable names are not candidates.
            return None
        if indices is not None:
            direct = tuple(receipt[i] for i in indices)
            return direct if direct != expected else None
    word: list[_Operand] = []
    for item in receipt:
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            return None
        name, wires, angles = item
        if (
            type(name) is not str
            or name not in _DIRECT_GATES
            or not isinstance(wires, (list, tuple))
            or len(wires) != (2 if name in {"cx", "cz", "cy", "rxx", "ryy"} else 1)
            or any(type(q) is not int or not 0 <= q < reference.n_wires for q in wires)
            or len(set(wires)) != len(wires)
            or not isinstance(angles, (list, tuple))
            or len(angles) != int(name.startswith("r"))
            or any(
                type(v) is not float or not isfinite(v) or abs(v) > 1e4 for v in angles
            )
        ):
            return None
        word.append((name, tuple(wires), tuple(angles)))
    result = _replay_source(reference.n_wires, tuple(word))
    if result is None:
        return None
    reduced, direct = result
    if (
        reduced != (expected if expected is not None else _operands(reference))
        or direct == reduced
    ):
        return None
    return direct


def _immutable_record(value: object) -> bool:
    """Only retain compiler-produced, deeply immutable operand tuples."""
    if value is None:
        return True
    if type(value) is not tuple or len(value) > 4096:
        return False
    for item in value:
        if type(item) is not tuple or len(item) != 3:
            return False
        name, wires, angles = item
        if (
            type(name) is not str
            or type(wires) is not tuple
            or type(angles) is not tuple
            or len(wires) > 2
            or len(angles) > 3
            or any(type(q) is not int for q in wires)
            or any(type(a) is not float for a in angles)
        ):
            return False
    return True


_ROUTE_LIMIT = 32
_PACKED_BUDGET = 512 * 1024
_RouteEntry = tuple[tuple[object, ...], bytes, tuple[int, ...], float]


class LocalTarget:
    """Keep placement fixed at block boundaries, including every feedback join."""

    def __init__(
        self,
        width: int,
        edges: tuple[tuple[int, int], ...],
        basis: tuple[str, ...],
        *,
        link_errors: tuple[float, ...] | None,
        optimization_level: int,
    ) -> None:
        # A small immutable snapshot avoids retaining circuits and makes
        # concurrent reads safe while the Rust router releases the GIL.
        self._routes: tuple[_RouteEntry, ...] = ()
        self._evictions = 0
        self._last_pulses: (
            tuple[tuple[object, ...], tuple[tuple[_Word, float], ...]] | None
        ) = None
        self.graph = CouplingMap(width, edges)
        self.edges = frozenset(edges)
        self.basis = basis
        self.pulse = "sx" if "sx" in basis else "rx"
        self.entangler = "cx" if "cx" in basis else "cz"
        self.level = optimization_level
        self.rates = (
            None
            if link_errors is None
            else LinkErrorRates(
                self.graph,
                {
                    (a, b): rate
                    for (a, b), rate in zip(edges, link_errors, strict=True)
                    if a < b
                },
            )
        )

    def _layout(
        self,
        width: int,
        requested: tuple[int, ...] | None,
        interactions: Sequence[tuple[int, ...]],
    ) -> tuple[int, ...]:
        if width > self.graph.n_qubits:
            raise ValueError("logical width exceeds the physical target")
        if requested is not None:
            if (
                len(requested) != width
                or len(set(requested)) != width
                or any(not 0 <= q < self.graph.n_qubits for q in requested)
            ):
                raise ValueError("initial layout must select distinct physical slots")
            return requested
        if self.level == 0 or (
            self.level == 1 and all(self.graph.has_edge(*pair) for pair in interactions)
        ):
            return tuple(range(width))
        layout = list(plan_dense_layout(CircuitIR(width, ()), self.graph))
        if not interactions or not self.graph.edges:
            return tuple(layout)
        # Anchor the first interaction on an available pair. Retain the dense
        # window for other operands, including workspace on wider devices.
        a, b = interactions[0]
        if self.rates is not None:
            left, right = min(self.rates.link_errors, key=lambda item: item[2])[:2]
        elif (layout[a], layout[b]) in self.edges:
            return tuple(layout)
        else:
            left, right = min(
                self.edges,
                key=lambda edge: (edge[0] != layout[a], edge[1] != layout[b], edge),
            )
        for index, slot in ((a, left), (b, right)):
            if slot in layout:
                layout[layout.index(slot)] = layout[index]
            layout[index] = slot
        return tuple(layout)

    def _decompose(self, op: Instruction) -> tuple[tuple[Instruction, ...], float]:
        if op.name in self.basis and op.matrix is None:
            return (op,), 0.0
        if len(op.wires) == 1:
            if op.matrix is not None:
                local = synthesize_one_qubit_matrix(
                    op.matrix,
                    qubit=op.wires[0],
                    z_rotation="rz",
                    pulse_opcode=self.pulse,
                )
            else:
                local = synthesize_one_qubit(
                    op, z_rotation="rz", pulse_opcode=self.pulse
                )
            if local is None:
                raise ValueError(f"unsupported local gate {op.name}")
            return local, _local_phase(op, local)
        if len(op.wires) == 2 and op.name != "unitary":
            word = translate(
                op,
                can_run=lambda item: (
                    len(item.wires) == 1 or item.name == self.entangler
                ),
            )
            if word is not None and all(
                len(item.wires) == 1 or item.name == self.entangler for item in word
            ):
                parts = [self._decompose(item) for item in word]
                # The CPhase rule emits RZ(theta/2) instead of Phase(theta/2).
                correction = op.params["theta"] / 4 if op.name == "cphase" else 0.0
                return tuple(
                    leaf for part, _ in parts for leaf in part
                ), correction + fsum(p for _, p in parts)
        if len(op.wires) == 3:
            word = translate(op, can_run=lambda item: len(item.wires) <= 2)
            if word is not None and all(len(item.wires) <= 2 for item in word):
                parts = [self._decompose(item) for item in word]
                return tuple(leaf for part, _ in parts for leaf in part), fsum(
                    p for _, p in parts
                )
        if len(op.wires) != 2:
            raise ValueError(f"unsupported gate {op.name}")
        matrix = _pair_matrix(op)
        if matrix is None:
            raise ValueError(f"unsupported pair gate {op.name}")
        pair = (op.wires[0], op.wires[1])
        leaves = synthesize_two_qubit(
            matrix,
            qubits=pair,
            entangler=self.entangler,
            z_rotation="rz",
            pulse_opcode=self.pulse,
        )
        if leaves is not None:
            witness = _pulse_witness(matrix, leaves, pair)
            if witness is not None:
                return leaves, phase(witness[0])
        raise ValueError("pair synthesis changed the operator")

    def _block(
        self,
        ops: tuple[Instruction, ...],
        layout: tuple[int, ...],
        seed: int,
        *,
        restore: bool,
    ) -> tuple[list[Instruction], float, list[tuple[int, int]], list[int]]:
        source = CircuitIR(len(layout), ops)
        if self.level:
            source = merge_inverse_pairs(merge_self_inverse(source))
        mapped = []
        phases = []
        for op in source:
            gates, angle = self._decompose(op)
            phases.append(angle)
            mapped.extend(
                replace(g, wires=tuple(layout[w] for w in g.wires)) for g in gates
            )
        final = list(layout)
        program = CircuitIR(self.graph.n_qubits, tuple(mapped))
        if any(len(g.wires) == 2 and not self.graph.has_edge(*g.wires) for g in mapped):
            if (
                self.rates is None
                and find_spec("flagquantum.compiler._rust") is not None
            ):
                from .._rust import restore_static_layout, route_static_sabre

                events, placement = route_static_sabre(
                    [self.graph.neighbors(i) for i in range(self.graph.n_qubits)],
                    [g.wires for g in mapped],
                    seed,
                    (1, 2, 4, 8)[self.level],
                )
                routed = [
                    Instruction("swap", tuple(wires))
                    if index is None
                    else replace(mapped[index], wires=tuple(wires))
                    for index, wires in events
                ]
                if restore:
                    undo = [g for g in reversed(routed) if g.name == "swap"]
                    shorter = restore_static_layout(
                        placement, self.graph.edges, len(undo)
                    )
                    routed.extend(
                        undo
                        if shorter is None
                        else [Instruction("swap", tuple(pair)) for pair in shorter]
                    )
                else:
                    final = [placement[q] for q in layout]
                program = replace(program, instructions=tuple(routed))
            else:
                for gate in mapped:
                    if len(gate.wires) == 2:
                        try:
                            self.graph.distance(*gate.wires)
                        except ValueError as error:
                            raise ValueError(
                                "interaction spans disconnected components"
                            ) from error
                program = route_to_topology(
                    program,
                    self.rates or self.graph,
                    strategy="persistent_layout" if self.rates else "sabre",
                )
                if not restore:
                    placement = program.metadata["routing"][
                        "pre_restore_logical_to_physical"
                    ]
                    final = [placement[q] for q in layout]
                    program = remove_layout_restore(program)
        result = []
        swaps = []
        for gate in program:
            if gate.name == "swap":
                a, b = gate.wires
                swaps.append((a, b))
                if (a, b) not in self.edges:
                    a, b = b, a
                word, angle = _restore_word_with_phase(
                    self.graph, self.basis, ((a, b),)
                )
                phases.append(angle)
            else:
                word = [replace(gate, metadata={})]
            for leaf in word:
                if leaf.name == "cx" and leaf.wires not in self.edges:
                    a, b = leaf.wires
                    if (b, a) not in self.edges:
                        raise ValueError("disconnected physical slots")
                    result.extend(
                        _reverse_cx_native_word(a, b, pulse=self.pulse == "sx")
                    )
                    if self.pulse == "sx":
                        phases.append(pi)
                else:
                    result.append(leaf)
        return result, fsum(phases), swaps, final

    def _pulse_candidates(
        self, program: CircuitIR
    ) -> list[tuple[tuple[Instruction, ...], float]]:
        """Compare direct and consolidated decompositions before placement."""
        parts = [self._decompose(op) for op in program]
        pulses = tuple(gate for word, _ in parts for gate in word)
        original_phase = fsum(angle for _, angle in parts)
        candidates = [(pulses, original_phase)]
        lowered = CircuitIR(program.n_wires, pulses)
        replacements: dict[int, tuple[Instruction, ...]] = {}
        corrections = [original_phase]
        for pair, indices in _collect_blocks(
            lowered, lambda i, pair: set(pulses[i].wires).issubset(pair)
        ):
            block = tuple(pulses[i] for i in indices)
            count = sum(op.name == "cx" for op in block)
            if count < 2:
                continue
            from .._rust import pulse_block

            factors = _pulse_factors(block)
            native = (
                None if factors is None else pulse_block(pair, factors, _FUSED_PRODUCT)
            )
            if native is not None:
                matrix, minimal = native
                if minimal:
                    continue
            else:
                matrix = _product(block, pair, matrix_reader=_numeric_matrix)
            if matrix is None:
                continue
            replacement = _shorter_pulses(matrix, pair, count)
            if replacement is None:
                continue
            leaves, angle = replacement
            corrections.append(angle)
            for i in indices:
                replacements[i] = ()
            replacements[indices[0]] = leaves
        if replacements:
            compact = tuple(
                item
                for i, op in enumerate(pulses)
                for item in replacements.get(i, (op,))
            )
            candidates.append((compact, fsum(corrections)))
        return candidates

    def _native_pulse_words(
        self, block: CircuitIR
    ) -> tuple[tuple[_Word, float], ...] | None:
        """Lower bound named gates together, retaining verified matrix leaves."""
        if set(self.basis) != {"rz", "sx", "x", "cx"}:
            return None
        from .._rust import lower_device_pulses

        operands: list[_Operand] = []
        phases: list[float] = []
        for op in block:
            if op.matrix is not None:
                leaves, angle = self._decompose(op)
                phases.append(angle)
                operands.extend(
                    (g.name, g.wires, tuple(g.params.values())) for g in leaves
                )
            else:
                if op.params and (
                    tuple(op.params) != _UNITARY_PARAMETER_NAMES.get(op.name)
                    or any(type(v) is not float for v in op.params.values())
                ):
                    return None
                operands.append((op.name, op.wires, tuple(op.params.values())))
        result = lower_device_pulses(
            operands,
            _FIXED_PULSES["sx"],
            _FIXED_PULSES["x"],
            _FUSED_PRODUCT,
            _MAX_BLOCK_OPERATIONS,
        )
        if result is None:
            return None
        raw, corrections, blocks = result
        word = tuple((name, tuple(wires), tuple(params)) for name, wires, params in raw)
        original = fsum((*phases, *corrections))
        replacements: dict[int, _Word] = {}
        angles = [original]
        for wires, indices, count, matrix in blocks:
            proposal = _device_cx_word(matrix, count)
            if proposal is None:
                replacement = _shorter_pulses(matrix, (wires[0], wires[1]), count)
                if replacement is None:
                    continue
                leaves, angle = replacement
                pulses = tuple(
                    (g.name, g.wires, tuple(g.params.values())) for g in leaves
                )
            else:
                relative, scalar = proposal
                angle = phase(scalar)
                pulses = tuple(
                    (name, tuple(wires[q] for q in slots), tuple(params))
                    for name, slots, params in relative
                )
            angles.append(angle)
            for i in indices:
                replacements[i] = ()
            replacements[indices[0]] = pulses
        if not replacements:
            return ((word, original),)
        compact = tuple(
            item for i, op in enumerate(word) for item in replacements.get(i, (op,))
        )
        return ((word, original), (compact, fsum(angles)))

    def _pulse_words(self, block: CircuitIR) -> tuple[tuple[_Word, float], ...]:
        """Reuse target-local decompositions across seeds and layouts.

        Snapshot matrix contents and parameters instead of keying by tensor
        identity. No routed output, live tensors or instructions are retained.
        """
        key = None
        if len(block) <= 256:
            key = tuple(
                (
                    op.name,
                    op.wires,
                    tuple(op.params.items()),
                    None
                    if op.matrix is None
                    else tuple(tuple(row) for row in op.matrix),
                )
                for op in block
            )
            cached = self._last_pulses
            if cached is not None and cached[0] == key:
                return cached[1]
        words = self._native_pulse_words(block) or tuple(
            (
                tuple((op.name, op.wires, tuple(op.params.values())) for op in pulses),
                scalar,
            )
            for pulses, scalar in self._pulse_candidates(block)
        )
        if key is not None:
            self._last_pulses = (key, words)
        return words

    @cached_property
    def _topology(self) -> object:
        """Share immutable graph data across all candidate routes on this target."""
        from .._rust import prepare_topology

        return prepare_topology(self.graph.n_qubits, self.graph.edges)

    def _replay_products(
        self,
        word: _Word,
        operands: Sequence[tuple[str, tuple[int, ...], tuple[object, ...]]],
        matrices: dict[int, _MatrixValues],
        seed: int,
    ) -> tuple[list[_Block], _PackedRoute] | None:
        """Route an immutable, exactly replayed record without rebuilding its IR."""
        from .._rust import compile_sx_cx_word, verified_products

        width = self.graph.n_qubits
        if any(len(operands[i][1]) != 2 for i in matrices):
            return None
        actual = [
            (name, wires, (), matrices[i])
            if i in matrices
            else (name, wires, params, None)
            for i, (name, wires, params) in enumerate(operands)
        ]
        try:
            replay = verified_products(width, word, actual)
        except (OverflowError, UnicodeError):
            return None
        if replay is None:
            return None
        products, indices = replay
        route = compile_sx_cx_word(
            width, self._topology, tuple(word[i] for i in indices), seed, 8, True
        )
        if route is None:
            return None
        gates, mapping, angle = route
        return products, (bytes(gates), mapping, angle + 0.0)

    def _finish_closed(
        self,
        route: _PackedRoute,
        raw: _Word | None,
        replay: tuple[_Word, _PackedRoute] | None,
        seed: int,
        reduced: _Word | None = None,
        fold_phase: bool = False,
    ) -> _PackedRoute:
        """Cancel commuting CXs and compare optional pre-routing reductions."""
        from .._rust import (
            cancel_packed_cx,
            compact_schedule,
            compact_swaps,
            compile_sx_cx_word,
            consolidated_routes,
            optimize_level_two,
        )

        width = self.graph.n_qubits

        def cancel(gates: bytes) -> bytes:
            shorter = cancel_packed_cx(width, gates)
            return gates if shorter is None else bytes(shorter)

        packed, placement, angle = route
        packed = cancel(packed)

        def improve(
            candidate: bytes,
            mapping: list[int],
            scalar: float,
            *,
            limit_length: bool = False,
        ) -> bool:
            nonlocal packed, placement, angle
            best = _packed_cost(packed, width, scalar=angle)
            score = _packed_cost(candidate, width, scalar=scalar)
            if (
                score >= best
                or score[1] > best[1]
                or (limit_length and score[2] > best[2])
            ):
                return False
            packed, placement, angle = candidate, mapping, scalar
            return True

        if replay is not None and replay[1] is not route:
            direct, (other, mapping, scalar) = replay
            # A losing replay can overtake the selected schedule only if
            # commutation removes gates. A change of winner warrants the
            # reference 20-trial budget (pipeline.rs, route_operand_dag_with_cost).
            shorter = cancel_packed_cx(width, other)
            if shorter is not None and improve(bytes(shorter), mapping, scalar):
                extra = compile_sx_cx_word(
                    width, self._topology, direct, seed, 20, True
                )
                if extra is not None:
                    gates, mapping, scalar = extra
                    improve(cancel(bytes(gates)), mapping, scalar)
        rotation_routes = []
        chain = None
        if raw is not None:
            try:
                if width == 6 and len(self.graph.edges) == 5 and 24 <= len(raw) <= 64:
                    from .._rust import chain_routes

                    alternatives, exact, option = chain_routes(
                        self._topology, seed, raw
                    )
                    chain = (exact, option)
                else:
                    alternatives = consolidated_routes(self._topology, seed, raw)
            except ValueError as exc:
                # Only the incumbent may have removed a disconnected interaction.
                if str(exc) != "interaction spans disconnected components":
                    raise
                alternatives = []
            if alternatives and any(op[0] in {"rxx", "ryy"} for op in raw):
                # Compare rotation products only after the existing route
                # has received its full scheduling and cancellation passes.
                rotation_routes = alternatives
            else:
                for (gates, mapping, scalar), phases in alternatives:
                    improve(cancel(bytes(gates)), mapping, scalar + fsum(phases))
        original = raw if raw is not None else replay[0] if replay else None
        if (
            original is not None
            and 4 <= width <= 6
            and len(self.graph.edges) == width - 1
        ):
            from .._rust import exact_path_word

            exact = (
                chain[0]
                if chain is not None
                else exact_path_word(self._topology, original)
            )
            if exact is not None:
                gates, mapping, scalar = exact
                won = improve(cancel(bytes(gates)), mapping, scalar, limit_length=True)
                if not won and width > 4:
                    if chain is not None:
                        option = chain[1]
                    elif (
                        alternate := _reverse_repeated_products(original)
                    ) is not None:
                        option = compile_sx_cx_word(
                            width, self._topology, alternate, seed, 8, True
                        )
                    else:
                        option = None
                    if option is not None:
                        gates, mapping, scalar = option
                        improve(
                            cancel(bytes(gates)), mapping, scalar, limit_length=True
                        )

        scheduled = compact_schedule(
            self._topology, packed, 2 if remainder(angle, tau) else 0
        )
        if scheduled is not None:
            packed = bytes(scheduled)
        if (
            original is not None
            and 4 <= width <= 8
            and len(self.graph.edges) * 2 < width * (width - 1)
        ):
            from .._rust import layout_word

            ceiling = _packed_cost(packed, width, scalar=angle)[0]
            refined = layout_word(self._topology, original, seed, ceiling)
            if refined is not None:
                rotation_routes.append((refined, ()))
        product_word = reduced if reduced is not None else original
        # Two full product orientations already consume the route budget
        # on longer sparse words. A layout-only candidate costs one slot.
        if (
            product_word
            and width <= 8
            and (width < 6 or len(product_word) < 24 or len(rotation_routes) < 2)
        ):
            from .._rust import short_product_routes

            rotation_routes.extend(
                short_product_routes(self._topology, seed, product_word)
            )
        for (gates, mapping, scalar), phases in rotation_routes:
            scalar += fsum(phases)
            candidate = cancel(bytes(gates))
            scheduled = compact_schedule(
                self._topology, candidate, 2 if remainder(scalar, tau) else 0
            )
            if scheduled is not None:
                candidate = bytes(scheduled)
            improve(candidate, mapping, scalar, limit_length=True)
        if 3 <= width <= 8 and len(self.graph.edges) * 2 < width * (width - 1):
            moved = compact_swaps(
                self._topology, packed, 2 if remainder(angle, tau) else 0
            )
            if moved is not None:
                packed = bytes(moved)
        optimized = optimize_level_two(self._topology, packed, angle)
        if optimized is not None:
            gates, scalar = optimized
            improve(bytes(gates), placement, scalar, limit_length=True)
        prepared = None
        reflection_ceiling: int | None = None
        retry: tuple[tuple[int, int, int], tuple[bytes, float] | None] | None = None
        if (
            original is not None
            and 3 <= width <= 8
            and len(self.graph.edges) * 2 < width * (width - 1)
        ):
            from .._rust import restored_placement

            ceiling, depth, size = _packed_cost(packed, width, scalar=angle)
            if fold_phase and 4 <= width <= 6 and len(original) <= 25:
                reflection_ceiling = ceiling
            if (
                reflection_ceiling is not None
                and width == 4
                and len(self.graph.edges) == 3
                and 12 <= ceiling < 16
                and len(original) >= 16
                and sum(op[0] in {"cz", "rxx", "ryy"} for op in original) >= 6
            ):
                from .._rust import placement_pair

                placed, prepared = placement_pair(
                    self._topology, original, seed, (ceiling, depth, size)
                )
            else:
                placed = restored_placement(
                    self._topology, original, seed, ceiling, (depth, size)
                )
            if placed is not None:
                gates, mapping, scalar = placed
                candidate = bytes(gates)
                cost = _packed_cost(candidate, width, scalar=scalar)
                if cost[:2] <= (ceiling, depth) and cost[1] <= depth:
                    if cost < (ceiling, depth, size) and cost[2] <= size:
                        packed, placement, angle = candidate, mapping, scalar
                    elif (
                        fold_phase
                        and cost[:2] < (ceiling, depth)
                        and cost[2] == size + 1
                        and remainder(scalar, tau)
                    ):
                        # The final decoder uses this same site to remove
                        # exactly one gate without increasing the depth.
                        from .._rust import phase_site

                        if phase_site(candidate, width) is not None:
                            packed, placement, angle = candidate, mapping, scalar
                if (
                    fold_phase
                    and candidate != packed
                    and cost[0] < ceiling
                    and mapping == list(range(width))
                    and placement == mapping
                ):
                    retry = ((ceiling, depth, size), (candidate, scalar))
            elif (
                fold_phase
                and len(self.graph.edges) == width - 1
                and len(original) <= 32
                and ceiling > 2 * len(original)
                and placement == list(range(width))
            ):
                # A failed forward placement with more than two CXs per
                # source operation can justify one reverse search.
                retry = ((ceiling, depth, size), None)
        elif original is not None and 2 <= width <= 8:
            from .._rust import symmetric_decompositions

            alternative = symmetric_decompositions(
                self._topology,
                original,
                seed,
                _packed_cost(packed, width, scalar=angle),
            )
            if alternative is not None:
                gates, mapping, scalar = alternative
                improve(bytes(gates), mapping, scalar, limit_length=True)
        if fold_phase:
            from .._rust import bidirectional_schedule

            repair = bool(remainder(angle, tau))
            scheduled = bidirectional_schedule(packed, width, repair)
            if scheduled is not None:
                packed = bytes(scheduled)
            if retry is not None and original is not None:
                from .._rust import retry_restored

                bound, rejected = retry
                improved = retry_restored(
                    self._topology,
                    original,
                    seed,
                    bound,
                    (packed, repair),
                    rejected,
                    prepared,
                )
                if improved is not None:
                    packed, angle = bytes(improved[0]), improved[1]
            if 4 <= width <= 8:
                from .._rust import compact_path_windows

                shorter = compact_path_windows(
                    self._topology, packed, bool(remainder(angle, tau))
                )
                if shorter is not None:
                    packed = bytes(shorter)
            if (
                reflection_ceiling is not None
                and original is not None
                and placement == list(range(width))
            ):
                if width == 4:
                    from .._rust import finish_sparse

                    result = finish_sparse(
                        self._topology,
                        original,
                        seed,
                        reflection_ceiling,
                        packed,
                        angle,
                    )
                    if result is not None:
                        packed, angle = bytes(result[0]), result[1]
                    return packed, placement, angle
                from .._rust import reflected_placement

                reflected = reflected_placement(
                    self._topology,
                    original,
                    seed,
                    reflection_ceiling,
                    (packed, bool(remainder(angle, tau))),
                )
                if reflected is not None:
                    packed, angle = bytes(reflected[0]), reflected[1]
            if 4 <= width <= 6:
                from .._rust import resynthesize_schedule

                final = resynthesize_schedule(self._topology, packed, angle)
                if final is not None:
                    packed, angle = bytes(final[0]), final[1]
                if original is None or len(original) > 64:
                    return packed, placement, angle
                threshold = width * (width + 2)
                if len(original) <= 32:
                    threshold = 10 if width == 4 else 4 * width
                    if (
                        width == 4
                        and len(self.graph.edges) == 6
                        and len(original) <= 24
                    ):
                        threshold = 4
                if (
                    (width == 4 and len(original) <= 16 and len(self.graph.edges) == 3)
                    or packed[::17].count(b"C") >= threshold
                ) and placement == list(range(width)):
                    from .._rust import retry_closed_route

                    retried = retry_closed_route(
                        self._topology,
                        original,
                        seed,
                        (packed, bool(remainder(angle, tau))),
                    )
                    if retried is not None:
                        packed, angle = bytes(retried[0]), retried[1]
        return packed, placement, angle

    def _packed_candidate(
        self,
        block: CircuitIR,
        start: tuple[int, ...],
        seed: int,
        closed: bool,
        *,
        cx_first: bool,
    ) -> _PackedRoute | None:
        from .._rust import compile_sx_cx_word

        if self.level:
            block = merge_inverse_pairs(merge_self_inverse(block))
        # The native named-gate entry point rejects opaque matrices.
        # Avoid constructing and transferring a word it cannot consume.
        packed_result = None
        if not any(op.matrix is not None for op in block):
            packed_result = compile_sx_cx_word(
                self.graph.n_qubits,
                self._topology,
                [
                    (
                        op.name,
                        tuple(start[q] for q in op.wires),
                        tuple(op.params.values()),
                    )
                    for op in block
                ],
                seed,
                8 if closed else (1, 2, 4, 8)[self.level],
                closed,
            )
        adjustment = 0.0
        if packed_result is None and closed and all(len(op.wires) <= 2 for op in block):
            choices = []
            for pulses, scalar in self._pulse_words(block):
                option = compile_sx_cx_word(
                    self.graph.n_qubits,
                    self._topology,
                    pulses,
                    seed,
                    8,
                    True,
                )
                if option is not None:
                    choices.append((option, scalar))
            if choices:
                packed_result, adjustment = min(
                    choices,
                    key=lambda item: _packed_cost(
                        item[0][0],
                        self.graph.n_qubits,
                        scalar=item[0][2] + item[1] if cx_first else None,
                    ),
                )
        if packed_result is None:
            return None
        packed, placement, angle = packed_result
        return bytes(packed), placement, angle + adjustment

    def compile(
        self,
        operations: Sequence[tuple[str, Sequence[int], Sequence[float]]],
        seed: int,
        logical_width: int | None = None,
        initial_layout: Sequence[int] | None = None,
    ) -> tuple[list[tuple[str, list[int], list[float]]], list[int], list[int], float]:
        """Compile the numeric gate-list interface through the local device path."""
        from ...core.operators.schema import OPERATOR_SCHEMAS
        from ..optimization.one_qubit_optimization import _scalar_angle
        from .upstream_static_compilation import _upstream_matrix_values

        width = self.graph.n_qubits if logical_width is None else logical_width
        if not 0 < width <= self.graph.n_qubits:
            raise ValueError(
                "logical width must be positive and fit the physical target"
            )
        layout = None if initial_layout is None else tuple(initial_layout)
        if layout is not None:
            self._layout(width, layout, ())
        source = []
        for name, operands, parameters in operations:
            names = _UNITARY_PARAMETER_NAMES.get(name)
            if names is None:
                raise ValueError(f"unsupported opcode: {name}")
            wires = tuple(operands)
            angles = tuple(map(float, parameters))
            if (
                len(wires) != OPERATOR_SCHEMAS[name].arity
                or len(set(wires)) != len(wires)
                or any(not 0 <= q < width for q in wires)
                or len(names) != len(angles)
                or not all(map(isfinite, angles))
            ):
                raise ValueError(f"invalid operands for opcode {name}")
            source.append(
                Instruction(name, wires, dict(zip(names, angles, strict=True)))
            )
        packed, initial, final, phase = self.compile_device_circuit(
            CircuitIR(width, tuple(source)),
            _UNITARY_PARAMETER_NAMES,
            _scalar_angle,
            seed,
            layout,
            _upstream_matrix_values,
        )
        gates = []
        for tag, left, right, angle in _DEVICE_GATE.iter_unpack(packed):
            name = _DEVICE_OPCODE[tag]
            slots = [left, right] if name in ("cx", "cz") else [left]
            gates.append((name, slots, [angle] if name in ("rx", "rz") else []))
        return gates, initial, final, phase

    def compile_device_circuit(
        self,
        source: CircuitIR,
        schemas: dict[str, tuple[str, ...]],
        scalar_angle: Callable[[object], float | None],
        seed: int,
        initial_layout: tuple[int, ...] | None,
        matrix_values: Callable[[Instruction], _MatrixValues],
        *,
        restore: bool = False,
        fold_phase: bool = False,
        prefer_entangling_depth: bool = False,
        verify_entangling_depth: bool = True,
        canonical_instructions: Sequence[Mapping[str, object]] | None = None,
    ) -> tuple[bytes, list[int], list[int], float]:
        if canonical_instructions is not None:
            source = CircuitIR.from_dict(
                {**source.to_dict(), "instructions": list(canonical_instructions)}
            )
        # Only an automatically placed, fully restored circuit may change
        # the layout at both ends of the program.
        closed = (
            restore
            and initial_layout is None
            and self.level == 2
            and source.n_wires == self.graph.n_qubits
        )
        packed_target = (
            len(source) > 0
            and self.rates is None
            and set(self.basis) == {"rz", "sx", "x", "cx"}
            and all((b, a) in self.edges for a, b in self.edges)
            and find_spec("flagquantum.compiler._rust") is not None
        )
        # Read live tensor values and canonical angles once. A hit proves the
        # exact matrix values already passed the unitary check on insertion.
        # Never retain caller-owned tensors or mutable matrix rows.
        operands = []
        matrices: dict[int, _MatrixValues] = {}
        for index, op in enumerate(source):
            if op.metadata and not (
                op.name == "unitary"
                and op.matrix is not None
                and len(op.wires) == 2
                and not op.params
                and tuple(op.metadata) == ("local_unitary_block",)
                and op.metadata["local_unitary_block"] is True
            ):
                raise ValueError("unsupported device instruction metadata")
            if op.matrix is not None:
                matrix = matrix_values(op)
                matrices[index] = matrix
                operands.append(("unitary", op.wires, tuple(map(tuple, matrix))))
            else:
                operands.append(_upstream_gate_operands(op, scalar_angle=scalar_angle))

        key = None
        word = tuple(operands) if closed and not matrices else None
        if packed_target and closed and len(operands) <= 256:
            product_record = source.metadata.get("local_product_word")
            source_record = source.metadata.get("local_source_word")
            routes = self._routes
            known = any(
                entry[0][2] is product_record and entry[0][3] is source_record
                for entry in routes
            )
            if known or (
                _immutable_record(product_record) and _immutable_record(source_record)
            ):
                key = (
                    seed,
                    word if word is not None else tuple(operands),
                    product_record,
                    source_record,
                    fold_phase,
                )
                for index, entry in enumerate(routes):
                    if entry[0] == key:
                        if index:
                            self._routes = (
                                (entry,) + routes[:index] + routes[index + 1 :]
                            )
                        _, packed, final, angle = entry
                        return packed, list(range(source.n_wires)), list(final), angle

        # Closed routes start at identity. The validated operand snapshot
        # already has schema order, so the native cancellation passes can
        # consume it directly. Unsupported gates still use the full IR path.
        packed_result = None
        if packed_target and word is not None:
            from .._rust import compile_sx_cx_word

            route = compile_sx_cx_word(
                source.n_wires, self._topology, word, seed, 8, True, True
            )
            if route is not None:
                gates, mapping, angle = route
                packed_result = (bytes(gates), mapping, angle + 0.0)

        if packed_target and matrices:
            from .._rust import is_unitary_operator

        for index, matrix in matrices.items():
            wires = operands[index][1]
            verify = local_unitary if len(wires) == 1 else pair_unitary
            # A negative answer at synthesis precision is inconclusive.
            if not (
                packed_target and len(wires) == 2 and is_unitary_operator(matrix)
            ) and not verify(matrix):
                raise ValueError("matrix must satisfy unitary constraints")

        # Replay against the validated snapshot. Only pulse alternatives or
        # a failed replay need a second set of bound instruction objects.
        products: list[_Block] = []
        named_word = None
        if matrices and key is not None and key[2] is not None:
            replay = self._replay_products(key[2], operands, matrices, seed)
            if replay is not None:
                products, packed_result = replay
                named_word = key[2]
        needs_pulses = named_word is not None and any(
            name in {"rxx", "ryy"} for name, _, _ in operands
        )
        bound = []
        if packed_result is None or needs_pulses:
            for index, op in enumerate(source):
                if index in matrices:
                    matrix = matrices[index]
                    bound.append(
                        replace(op, name="unitary", matrix=matrix, metadata={})
                    )
                else:
                    name, wires, angles = operands[index]
                    # Reuse a canonical source instruction only after validating
                    # its operands. Packed parameters must follow schema order.
                    keys = schemas[name]
                    if (
                        name == op.name
                        and tuple(op.params) == keys
                        and all(
                            x is y
                            for x, y in zip(op.params.values(), angles, strict=True)
                        )
                    ):
                        bound.append(op)
                    else:
                        bound.append(
                            Instruction(
                                name, wires, dict(zip(keys, angles, strict=True))
                            )
                        )
        # Closed routing always starts and ends at identity. Defer the
        # dense placement until the general fallback actually needs it.
        layout = (
            None
            if closed
            else self._layout(
                source.n_wires,
                initial_layout,
                [g.wires for g in bound if len(g.wires) == 2],
            )
        )
        if packed_target and (closed or not matrices):
            from .._rust import compile_sx_cx_word

            start = tuple(range(source.n_wires)) if layout is None else layout
            if (
                closed
                and matrices
                and named_word is None
                and "local_product_word" in source.metadata
            ):
                named = _verified_named_word(
                    source.n_wires,
                    source.metadata["local_product_word"],
                    bound,
                    schemas,
                    products,
                )
                if named is not None:
                    named_word = _operands(named)
                    packed_result = self._packed_candidate(
                        named, start, seed, closed, cx_first=True
                    )
                    needs_pulses = any(op.name in {"rxx", "ryy"} for op in bound)
            block = (
                CircuitIR(source.n_wires, tuple(bound))
                if (named_word is None and packed_result is None) or needs_pulses
                else source
            )
            if named_word is None and packed_result is None:
                packed_result = self._packed_candidate(
                    block, start, seed, closed, cx_first=False
                )
            candidates = [packed_result]
            source_route = None
            if needs_pulses:
                candidates.append(
                    self._packed_candidate(block, start, seed, closed, cx_first=True)
                )
            if named_word is not None:
                from .._rust import product_routes

                for (gates, mapping, angle), phases in product_routes(
                    source.n_wires, self._topology, seed, named_word, products
                ):
                    candidates.append((bytes(gates), mapping, angle + fsum(phases)))
            if (
                closed
                and "local_source_word" in source.metadata
                and (named_word is not None or not matrices)
            ):
                receipt = source.metadata["local_source_word"]
                direct = _direct_candidate(
                    receipt,
                    block,
                    immutable=key is not None and receipt is key[3],
                    expected=named_word if named_word is not None else word,
                )
                if direct is not None:
                    # Reduction can remove an interaction across disconnected
                    # components. The optional route must not invalidate the
                    # already legal reduced program in that case.
                    if len(self.graph.edges) * 2 == source.n_wires * (
                        source.n_wires - 1
                    ) and any(op[0] == "cz" for op in direct):
                        from .._rust import cz_routes

                        for gates, mapping, angle in cz_routes(
                            self._topology, direct, seed
                        ):
                            candidates.append((bytes(gates), mapping, angle))
                    else:
                        try:
                            alternate = compile_sx_cx_word(
                                source.n_wires, self._topology, direct, seed, 8, True
                            )
                        except ValueError as exc:
                            if str(exc) != "interaction spans disconnected components":
                                raise
                            alternate = None
                        if alternate is not None:
                            gates, mapping, angle = alternate
                            option = (bytes(gates), mapping, angle)
                            candidates.append(option)
                            source_route = (direct, option)
            if len(candidates) > 1:
                packed_result = min(
                    (c for c in candidates if c is not None),
                    key=lambda c: _packed_cost(c[0], source.n_wires, scalar=c[2]),
                    default=None,
                )
            if packed_result is not None:
                packed, placement, angle = packed_result
                if closed:
                    raw = word if key is not None and key[2:4] == (None, None) else None
                    packed, placement, angle = self._finish_closed(
                        packed_result, raw, source_route, seed, named_word, fold_phase
                    )
                final_slots = tuple(placement[q] for q in start)
                if key is not None and len(packed) <= 128 * 1024:
                    # Preserve the most recent prefix under both limits.
                    # Concurrent misses can complete with an identical key.
                    budget = _PACKED_BUDGET - len(packed)
                    retained: list[_RouteEntry] = [
                        (key, bytes(packed), final_slots, angle)
                    ]
                    for entry in self._routes:
                        if len(retained) == _ROUTE_LIMIT or len(entry[1]) > budget:
                            # Bimodal insertion protects a reused working set
                            # from a scan. Periodically admit a new route at
                            # the front so a changed workload can take over.
                            self._evictions = (self._evictions + 1) % 8
                            if self._evictions:
                                retained.append(retained.pop(0))
                            break
                        if entry[0] != key:
                            retained.append(entry)
                            budget -= len(entry[1])
                    self._routes = tuple(retained)
                return bytes(packed), list(start), list(final_slots), angle
        if layout is None:
            layout = self._layout(
                source.n_wires,
                initial_layout,
                [g.wires for g in bound if len(g.wires) == 2],
            )
        word, angle, _, final = self._block(tuple(bound), layout, seed, restore=False)
        packed = b"".join(
            _DEVICE_GATE.pack(
                _TAGS[g.name],
                g.wires[0],
                g.wires[1] if len(g.wires) == 2 else 0,
                g.params.get("theta", 0.0),
            )
            for g in word
        )
        return packed, list(layout), final, angle

    compile_foldable_device_circuit = partialmethod(
        compile_device_circuit, restore=True, fold_phase=True
    )
    compile_restored_device_circuit = partialmethod(
        compile_device_circuit, restore=True
    )

    def compile_feedback(
        self,
        word: _FeedbackInputWord,
        logical_width: int,
        classical_width: int,
        seed: int,
        initial_layout: tuple[int, ...] | None = None,
    ) -> tuple[_FeedbackWord, list[int], list[int], list[_NativeBranchTrace]]:
        from .upstream_feedback_compilation import _decode_feedback

        interactions = [
            op.wires for op in _decode_feedback(word, None) if len(op.wires) == 2
        ]
        layout = self._layout(logical_width, initial_layout, interactions)
        initial = layout
        result: _FeedbackWord = []
        traces: list[_NativeBranchTrace] = []

        def flush(
            block: list[Instruction],
            emitted: list[_FeedbackInputOperation],
            swaps: list[tuple[int, int]],
        ) -> None:
            nonlocal layout
            if block:
                # An unconditional route updates the placement used by later
                # operations. A guarded block must rejoin at its entry layout.
                gates, _, moves, placed = self._block(
                    tuple(block), layout, seed, restore=guard is not None
                )
                layout = tuple(placed)
                # Compact only inside the current branch, between writes.
                # Keep the original CZ count for branch routing evidence.
                if (
                    self.level
                    and self.entangler == "cz"
                    and self.pulse == "rx"
                    and find_spec("flagquantum.compiler._rust") is not None
                    and all(g.name in ("rx", "rz", "cz") for g in gates)
                ):
                    from .._rust import compact_physical_rotations

                    names = ("rx", "rz", "cz")
                    compact = compact_physical_rotations(
                        self.graph.n_qubits,
                        [
                            (
                                names.index(g.name),
                                g.wires[0],
                                g.wires[-1],
                                g.params.get("theta", 0.0),
                            )
                            for g in gates
                        ],
                        False,
                    )
                    if len(compact) < len(gates) and sum(
                        op == 2 for op, *_ in compact
                    ) == sum(g.name == "cz" for g in gates):
                        gates = [
                            Instruction(
                                names[op],
                                (a, b) if op == 2 else (a,),
                                {} if op == 2 else {"theta": theta},
                            )
                            for op, a, b, theta in compact
                        ]
                swaps.extend(moves)
                emitted.extend((_upstream_gate_operands(g), None) for g in gates)
                block.clear()

        for guard, operations in word:
            block: list[Instruction] = []
            emitted: list[_FeedbackInputOperation] = []
            swaps: list[tuple[int, int]] = []
            for operation in operations:
                if len(operation) == 3:
                    flush(block, emitted, swaps)
                    emitted.append(operation)
                    continue
                (op,) = _decode_feedback([(None, [operation])], None)
                if op.name in ("measure", "reset"):
                    flush(block, emitted, swaps)
                    emitted.append(
                        (
                            (op.name, (layout[op.wires[0]],), ()),
                            op.metadata.get("classical_bit"),
                        )
                    )
                else:
                    block.append(op)
            flush(block, emitted, swaps)
            if emitted:
                if guard is not None:
                    slots = sorted(
                        {
                            w
                            for item in emitted
                            if len(item) == 2 and not isinstance(item[1], list)
                            for w in item[0][1]
                        }
                    )
                    traces.append(([(len(result), 0)], slots, swaps))
                result.append((guard, emitted))
        return result, list(initial), list(layout), traces
