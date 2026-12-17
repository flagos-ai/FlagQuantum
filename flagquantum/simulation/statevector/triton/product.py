"""Prepare zero-state product prefixes for eager CUDA statevector execution."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    import numpy as np

from flagquantum.core.ir.circuit import Instruction

from ...gate_matrix import gate_matrix
from .dense import (
    _can_precompose,
    _DenseRegion,
    _GateKey,
    _precompose_dense_array,
    _region_word,
    evolve_dense_vector,
    evolve_local_vector,
)

_PrefixGate = tuple[int, str, tuple[tuple[str, int | float], ...]]
ProductWord = tuple[_PrefixGate, ...]
_MAX_COMPONENT_WIRES = 3
_MAX_TABLE_WIRES = 14
_MAX_PREFIX_COMPONENT_WIRES = 8
_MAX_INDEXED_COMPONENT_WIRES = 13
_MAX_COMPACT_OUTPUT_WIRES = 19


@dataclass(frozen=True)
class _ExpandedSubsystem:
    amplitudes: torch.Tensor
    shape: tuple[int, ...]


@dataclass(frozen=True)
class _IndexedProduct:
    function: int
    left: torch.Tensor
    right: torch.Tensor
    left_wires: tuple[int, ...]
    right_wires: tuple[int, ...]


ProductSubsystem = (
    _ExpandedSubsystem | _IndexedProduct | tuple[torch.Tensor, torch.Tensor]
)
ProductPrefix = complex | ProductSubsystem


@dataclass(frozen=True)
class _ProductPartition:
    cut: int
    components: tuple[tuple[int, ...], ...]
    owners: tuple[int, ...]


@lru_cache(maxsize=64)
def _product_factors(n_qubits: int, word: ProductWord) -> np.ndarray:
    import numpy as np

    factors = np.zeros((n_qubits, 2), dtype=np.complex128)
    factors[:, 0] = 1
    with torch.inference_mode(False), torch.no_grad():
        for wire, name, params in word:
            matrix = gate_matrix(
                Instruction(name, (0,), params=dict(params)),
                bsz=1,
                device="cpu",
                dtype=torch.complex64,
            ).reshape(2, 2)
            factors[wire] = matrix.resolve_conj().numpy() @ factors[wire]
    factors.setflags(write=False)
    return factors


def _product_vector(factors: Iterable[np.ndarray]) -> np.ndarray:
    import numpy as np

    values = np.ones(1, dtype=np.complex128)
    for factor in factors:
        values = (values[:, None] * factor[None, :]).reshape(-1)
    return values


def _device_vector(values: np.ndarray, device: torch.device) -> torch.Tensor:
    import numpy as np

    return torch.from_numpy(values.astype(np.complex64)).to(device)


@lru_cache(maxsize=64)
def prepare_product_tables(
    n_qubits: int, word: ProductWord, device: torch.device
) -> ProductPrefix:
    import numpy as np

    factors = _product_factors(n_qubits, word)
    if np.all(factors[:, 0] == factors[:, 1]):
        return complex(np.prod(factors[:, 0]))
    # The high-address table is the outer index in row-major state order.
    left, right = np.array_split(factors, 2)
    with torch.inference_mode(False), torch.no_grad():
        return (
            _device_vector(_product_vector(left), device),
            _device_vector(_product_vector(right), device),
        )


def product_prefix_word(instructions: tuple[Instruction, ...]) -> ProductWord:
    """Identify a sufficiently wide unary prefix of a scalar program."""
    end = 0
    wires = set()
    for item in instructions:
        if len(item.wires) != 1:
            break
        end += 1
        wires.add(item.wires[0])
    if len(wires) < 8 or not all(_can_precompose(item) for item in instructions):
        return ()
    return tuple(
        (item.wires[0], item.name, tuple(sorted(item.params.items())))
        for item in instructions[:end]
    )


def prepare_product_prefix(
    instructions: tuple[Instruction, ...], n_qubits: int, device: torch.device
) -> tuple[int, ProductPrefix | None]:
    """Prepare only the prefix as a scalar or two compact tables."""
    word = product_prefix_word(instructions)
    return (
        (len(word), prepare_product_tables(n_qubits, word, device))
        if word
        else (0, None)
    )


@lru_cache(maxsize=64)
def _prepare_subsystem(
    n_qubits: int,
    prefix: ProductWord,
    active: tuple[int, ...],
    tail: tuple[_GateKey, ...],
    device: torch.device,
) -> ProductSubsystem | None:
    import numpy as np

    factors = _product_factors(n_qubits, prefix)
    spectators = np.delete(factors, active, axis=0)
    uniform = np.all(spectators[:, 0] == spectators[:, 1])
    first_low = n_qubits - len(active)
    if not uniform and active != tuple(range(first_low, n_qubits)):
        return None
    with torch.inference_mode(False), torch.no_grad():
        small = evolve_dense_vector(
            _product_vector(factors[list(active)]), len(active), tail
        )
        if uniform:
            shape = tuple(2 if wire in active else 1 for wire in range(n_qubits))
            return _ExpandedSubsystem(
                _device_vector(small * np.prod(spectators[:, 0]), device), shape
            )
        middle = min(n_qubits // 2, first_low)
        left = _product_vector(factors[:middle])
        right = _product_vector(factors[middle:first_low])
        return _device_vector(left, device), _device_vector(
            (right[:, None] * small[None, :]).reshape(-1), device
        )


@lru_cache(maxsize=64)
def _product_partition(
    n_qubits: int, operands: tuple[tuple[int, ...], ...]
) -> _ProductPartition | None:
    """Find a state-index cut that keeps every small interaction component intact."""
    parents = list(range(n_qubits))
    sizes = [1] * n_qubits

    def root(qubit: int) -> int:
        while qubit != parents[qubit]:
            parents[qubit] = parents[parents[qubit]]
            qubit = parents[qubit]
        return qubit

    for first, *others in operands:
        component = root(first)
        for wire in others:
            other = root(wire)
            if component == other:
                continue
            combined_size = sizes[component] + sizes[other]
            if combined_size > _MAX_COMPONENT_WIRES:
                return None
            if sizes[component] < sizes[other]:
                component, other = other, component
            parents[other] = component
            sizes[component] = combined_size

    grouped: dict[int, list[int]] = {}
    for wire in range(n_qubits):
        grouped.setdefault(root(wire), []).append(wire)
    components = tuple(tuple(wires) for wires in grouped.values())
    cuts = range(
        max(1, n_qubits - _MAX_TABLE_WIRES),
        min(n_qubits - 1, _MAX_TABLE_WIRES) + 1,
    )
    valid = (
        cut
        for cut in cuts
        if all(not wires[0] < cut <= wires[-1] for wires in components)
    )
    cut = min(valid, key=lambda index: abs(2 * index - n_qubits), default=None)
    if cut is None:
        return None
    owners = [0] * n_qubits
    for index, wires in enumerate(components):
        for wire in wires:
            owners[wire] = index
    return _ProductPartition(cut, components, tuple(owners))


@lru_cache(maxsize=64)
def _prepare_partition(
    n_qubits: int,
    prefix: ProductWord,
    partition: _ProductPartition,
    words: tuple[tuple[_GateKey, ...], ...],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    import numpy as np

    factors = _product_factors(n_qubits, prefix)
    cut = partition.cut
    left = np.ones((1,) * cut, dtype=np.complex128)
    right = np.ones((1,) * (n_qubits - cut), dtype=np.complex128)
    with torch.inference_mode(False), torch.no_grad():
        for wires, word in zip(partition.components, words, strict=True):
            small = evolve_dense_vector(
                _product_vector(factors[list(wires)]), len(wires), word
            )
            # Broadcast in original qubit order, including interleaved components.
            if wires[-1] < cut:
                shape = tuple(2 if wire in wires else 1 for wire in range(cut))
                left = left * small.reshape(shape)
            else:
                shape = tuple(
                    2 if wire in wires else 1 for wire in range(cut, n_qubits)
                )
                right = right * small.reshape(shape)
        return _device_vector(left.reshape(-1), device), _device_vector(
            right.reshape(-1), device
        )


def prepare_product_subsystem(
    prefix: ProductWord,
    tail: tuple[Instruction, ...],
    n_qubits: int,
    device: torch.device,
) -> ProductSubsystem | None:
    """Evolve small independent components before writing the full state."""
    if len(tail) < 16:
        return None
    active: set[int] = set()
    for instruction in tail:
        active.update(instruction.wires)
        if len(active) > _MAX_COMPONENT_WIRES:
            break
    else:
        wires = tuple(sorted(active))
        return _prepare_subsystem(
            n_qubits, prefix, wires, _region_word(tail, wires), device
        )

    partition = _product_partition(
        n_qubits, tuple(instruction.wires for instruction in tail)
    )
    if partition is None:
        return None
    grouped: list[list[Instruction]] = [[] for _ in partition.components]
    for instruction in tail:
        grouped[partition.owners[instruction.wires[0]]].append(instruction)
    words = tuple(
        _region_word(tuple(instructions), wires)
        for instructions, wires in zip(grouped, partition.components, strict=True)
    )
    return _prepare_partition(n_qubits, prefix, partition, words, device)


@lru_cache(maxsize=64)
def _prepare_expanded_prefix(
    n_qubits: int,
    prefix: ProductWord,
    components: tuple[tuple[int, ...], ...],
    words: tuple[tuple[_GateKey, ...], ...],
    device: torch.device,
    indexed: tuple[int, frozenset[int]] | None = None,
    wide_words: tuple[tuple[tuple[int, ...], tuple[_GateKey, ...]], ...] = (),
) -> _ExpandedSubsystem | _IndexedProduct | None:
    import numpy as np

    factors = _product_factors(n_qubits, prefix)
    spectators = np.delete(factors, sorted(w for c in components for w in c), axis=0)
    if not np.all(spectators[:, 0] == spectators[:, 1]):
        return None

    entries = tuple(zip(components, words, strict=True))
    with torch.inference_mode(False), torch.no_grad():
        scale = complex(np.prod(spectators[:, 0]))
        if indexed is None:
            table, active = _combine_prefix_table(factors, entries, scale, device)
            shape = tuple(2 if wire in active else 1 for wire in range(n_qubits))
            return _ExpandedSubsystem(table, shape)

        function, left_indices = indexed
        left, left_wires = _combine_prefix_table(
            factors,
            tuple(e for i, e in enumerate(entries) if i in left_indices),
            scale,
            device,
            wide_words,
        )
        right, right_wires = _combine_prefix_table(
            factors,
            tuple(e for i, e in enumerate(entries) if i not in left_indices),
            1,
            device,
            wide_words,
        )
        return _IndexedProduct(function, left, right, left_wires, right_wires)


def _combine_prefix_table(
    factors: np.ndarray,
    entries: tuple[tuple[tuple[int, ...], tuple[_GateKey, ...]], ...],
    scale: complex,
    device: torch.device,
    wide_words: tuple[tuple[tuple[int, ...], tuple[_GateKey, ...]], ...] = (),
) -> tuple[torch.Tensor, tuple[int, ...]]:
    import numpy as np

    active = tuple(sorted(wire for wires, _ in entries for wire in wires))
    combined = np.full((2,) * len(active), scale, dtype=np.complex128)
    for wires, word in entries:
        width = len(wires)
        initial = _product_vector(factors[list(wires)])
        if width > _MAX_PREFIX_COMPONENT_WIRES:
            local = {wire: index for index, wire in enumerate(wires)}
            matrices = (
                (
                    tuple(local[wire] for wire in region),
                    _precompose_dense_array(len(region), gates),
                )
                for region, gates in wide_words
                if region[0] in local
            )
            small = evolve_local_vector(initial, width, matrices)
        else:
            small = evolve_dense_vector(initial, width, word)
        local_shape = tuple(2 if wire in wires else 1 for wire in active)
        combined *= small.reshape(local_shape)
    return _device_vector(combined.reshape(-1), device), active


@lru_cache(maxsize=64)
def _indexed_product_map(
    n_qubits: int, left: tuple[int, ...], right: tuple[int, ...], device: torch.device
) -> torch.Tensor:
    """Pack both table offsets for each half of the state index."""
    import numpy as np

    low_bits = n_qubits // 2
    low_index = np.arange(1 << low_bits, dtype=np.int32)
    high_index = np.arange(1 << (n_qubits - low_bits), dtype=np.int32)
    low, high = np.zeros_like(low_index), np.zeros_like(high_index)
    for offset, wires in ((0, left), (16, right)):
        for dest, wire in enumerate(reversed(wires), start=offset):
            bit = n_qubits - 1 - wire
            if bit < low_bits:
                low |= ((low_index >> bit) & 1) << dest
            else:
                high |= ((high_index >> (bit - low_bits)) & 1) << dest
    with torch.inference_mode(False), torch.no_grad():
        return torch.from_numpy(np.concatenate((low, high))).to(device)


def _split_prefix_tables(
    components: Iterable[frozenset[int]], *, limit: int = _MAX_TABLE_WIRES
) -> frozenset[int]:
    """Choose a balanced partition without splitting any component."""
    choices: dict[int, frozenset[int]] = {0: frozenset()}
    total = 0
    for index, component in enumerate(components):
        total += len(component)
        choices.update(
            {
                width + len(component): group | {index}
                for width, group in choices.items()
                if width + len(component) <= limit
            }
        )
    valid = (width for width in choices if 0 < total - width <= limit)
    best = min(valid, key=lambda width: (abs(total - 2 * width), width), default=0)
    return choices[best]


def absorb_product_prefix_regions(
    prefix: ProductWord,
    instructions: tuple[Instruction, ...],
    regions: tuple[_DenseRegion, ...],
    n_qubits: int,
    device: torch.device,
) -> tuple[int, ProductSubsystem | None]:
    """Evaluate complete leading fusion regions before allocating the full state."""
    components: list[frozenset[int]] = []
    active: frozenset[int] = frozenset()
    compact_active = active
    consumed = compact_consumed = 0
    single_consumed = 0
    single_components: list[frozenset[int]] = []
    indexed: tuple[int, frozenset[int]] | None = None
    for start, stop, wires in regions:
        if start != consumed:
            break
        expanded = active.union(wires)
        if len(expanded) == n_qubits:
            break
        # Connecting any members of a component joins it in full.
        joined = frozenset(wires)
        untouched = []
        for component in components:
            if component.isdisjoint(wires):
                untouched.append(component)
            else:
                joined = joined | component
        indexed_width = len(expanded) > _MAX_TABLE_WIRES
        width_limit = (
            _MAX_INDEXED_COMPONENT_WIRES
            if indexed_width
            else _MAX_PREFIX_COMPONENT_WIRES
        )
        if len(joined) > width_limit:
            break
        candidate = [*untouched, joined]
        if indexed_width:
            if device.type != "cuda" or n_qubits > 2 * _MAX_TABLE_WIRES:
                break
            partition = _split_prefix_tables(candidate)
            if not partition:
                break
            if indexed is None:
                from ...kernels.triton.statevector.runtime_tile_aot import (
                    indexed_product_aot_function,
                )

                function = indexed_product_aot_function(device)
                if function is None:
                    break
            else:
                function = indexed[0]
            indexed = function, partition
        else:
            single_components, single_consumed = candidate, stop
        components = candidate
        active = expanded
        consumed = stop
        if len(active) <= _MAX_PREFIX_COMPONENT_WIRES:
            compact_active, compact_consumed = active, consumed

    def prepare(
        groups: list[frozenset[int]],
        length: int,
        layout: tuple[int, frozenset[int]] | None,
    ) -> ProductSubsystem | None:
        wires_by_group = tuple(tuple(sorted(group)) for group in groups)
        if layout is None:
            wires_by_group = tuple(sorted(wires_by_group))
        absorbed = instructions[:length]
        wide = {
            wire
            for group in wires_by_group
            if len(group) > _MAX_PREFIX_COMPONENT_WIRES
            for wire in group
        }
        words = tuple(
            (
                _region_word(
                    tuple(item for item in absorbed if item.wires[0] in wires),
                    wires,
                )
                if wires[0] not in wide
                else ()
            )
            for wires in wires_by_group
        )
        wide_words = tuple(
            (wires, _region_word(instructions[start:stop], wires))
            for start, stop, wires in regions
            if stop <= length and wires[0] in wide
        )
        return _prepare_expanded_prefix(
            n_qubits, prefix, wires_by_group, words, device, layout, wide_words
        )

    if indexed is not None:
        expanded_prefix = prepare(components, consumed, indexed)
        if expanded_prefix is not None:
            return consumed, expanded_prefix
    if single_consumed > compact_consumed:
        expanded_prefix = prepare(single_components, single_consumed, None)
        if expanded_prefix is not None:
            return single_consumed, expanded_prefix
    if not compact_consumed:
        return 0, None
    active_wires = tuple(sorted(compact_active))
    subsystem = _prepare_subsystem(
        n_qubits,
        prefix,
        active_wires,
        _region_word(instructions[:compact_consumed], active_wires),
        device,
    )
    return (compact_consumed, subsystem) if subsystem is not None else (0, None)


def materialize_product_subsystem(
    subsystem: ProductSubsystem, n_qubits: int, device: str
) -> torch.Tensor:
    return materialize_product_prefix(subsystem, n_qubits, device)


def _materialize_indexed_product(
    product: _IndexedProduct,
    n_qubits: int,
    left: tuple[int, ...],
    right: tuple[int, ...],
) -> torch.Tensor:
    from ...kernels.triton.statevector.runtime_tile_aot import (
        launch_indexed_product_aot,
    )

    index_map = _indexed_product_map(n_qubits, left, right, product.left.device)
    return launch_indexed_product_aot(
        product.function, product.left, product.right, index_map, n_qubits
    )


@dataclass(frozen=True)
class _WideBasisPartition:
    length: int
    groups: tuple[tuple[int, ...], ...]
    left: frozenset[int]


@lru_cache(maxsize=32)
def wide_basis_partition(
    qubits: tuple[tuple[int, ...], ...], n_qubits: int
) -> _WideBasisPartition | None:
    """Keep the longest prefix that fits two indexed tables without splitting a component."""
    if len(qubits) < 8:
        return None
    groups = tuple(frozenset((wire,)) for wire in range(n_qubits))
    left = _split_prefix_tables(groups, limit=16)
    consumed = 0
    for length, wires in enumerate(qubits, start=1):
        touched = tuple(group for group in groups if not group.isdisjoint(wires))
        if len(touched) > 1:
            joined = frozenset().union(*touched)
            if len(joined) > _MAX_PREFIX_COMPONENT_WIRES:
                break
            proposed = tuple(group for group in groups if group not in touched) + (
                joined,
            )
            placement = _split_prefix_tables(proposed, limit=16)
            if not placement:
                break
            groups, left = proposed, placement
        consumed = length
    if consumed < 8:
        return None
    return _WideBasisPartition(
        consumed, tuple(tuple(sorted(group)) for group in groups), left
    )


@lru_cache(maxsize=32)
def independent_prefix(
    pairs: tuple[tuple[int, ...], ...], n_qubits: int, previous: int
) -> tuple[tuple[int, ...], _WideBasisPartition] | None:
    """Pull independent operations before the first interaction between two tables."""
    # Bound planning and host evolution. Require at least two extra four-pair
    # passes worth of work before replacing the existing product prefix.
    if not 28 <= n_qubits <= 30 or not previous + 8 <= len(pairs) <= 512:
        return None
    best = None
    longest = previous + 7
    for split in sorted(range(n_qubits - 16, 17), key=lambda k: abs(2 * k - n_qubits)):
        # A delayed gate blocks both qubits for every later dependent gate.
        # Stable partition therefore preserves the complete order on each qubit.
        blocked: set[int] = set()
        early = []
        late = []
        for index, (a, b) in enumerate(pairs):
            if (a < split) != (b < split) or a in blocked or b in blocked:
                blocked.update((a, b))
                late.append(index)
            else:
                early.append(index)
        # Keep the more balanced split unless the extra work removed
        # amounts to at least one full four-pair launch.
        if len(early) >= longest + (4 if best is not None else 1):
            longest = len(early)
            groups = (tuple(range(split)), tuple(range(split, n_qubits)))
            best = (
                tuple(early + late),
                _WideBasisPartition(longest, groups, frozenset({0})),
            )
    return best


@lru_cache(maxsize=16)
def _component_vector(
    width: int, word: tuple[tuple[tuple[int, ...], bytes], ...]
) -> np.ndarray:
    import numpy as np

    initial = np.zeros(1 << width, dtype=np.complex128)
    initial[0] = 1
    result = initial
    for wires, data in word:
        matrix = np.frombuffer(data, dtype=np.complex64).reshape(4, 4)
        a, b = wires
        if b == a + 1:
            # Adjacent qubit axes already form contiguous groups of four.
            # Batch over higher bits without transposing the state twice.
            result = (matrix @ result.reshape(1 << a, 4, -1)).reshape(-1)
        else:
            result = evolve_local_vector(result, width, ((wires, matrix),))
    result.setflags(write=False)
    return result


def _wide_component_states(
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
    groups: tuple[tuple[int, ...], ...],
) -> tuple[np.ndarray, ...]:
    import numpy as np

    factors = []
    for group in groups:
        local = {wire: index for index, wire in enumerate(group)}
        if len(group) > _MAX_PREFIX_COMPONENT_WIRES:
            packed = tuple(
                (tuple(local[w] for w in pair), matrix.numpy().tobytes())
                for pair, matrix in zip(qubits, matrices, strict=True)
                if pair[0] in local
            )
            factors.append(_component_vector(len(group), packed))
            continue
        initial = np.zeros(1 << len(group), dtype=np.complex128)
        initial[0] = 1
        word = (
            (tuple(local[wire] for wire in pair), matrix.numpy())
            for pair, matrix in zip(qubits, matrices, strict=True)
            if pair[0] in local
        )
        factors.append(evolve_local_vector(initial, len(group), word))
    return tuple(factors)


def materialize_wide_basis_prefix(
    function: int,
    matrices: tuple[torch.Tensor, ...],
    qubits: tuple[tuple[int, ...], ...],
    n_qubits: int,
    device: torch.device,
    *,
    partition: _WideBasisPartition | None = None,
) -> torch.Tensor:
    """Evaluate a zero-state prefix in compact tables before writing the full state."""
    import numpy as np

    with torch.inference_mode(False), torch.no_grad():
        if partition is None:
            pivot = len(qubits) // 2
            active = {wire for pair in qubits for wire in pair}
            idle = tuple((wire,) for wire in range(n_qubits) if wire not in active)
            groups = qubits + idle
            # The indexed layout has sixteen offset bits per table.
            left = frozenset(range(pivot)) | frozenset(
                range(len(qubits), len(qubits) + min(len(idle), 16 - 2 * pivot))
            )
            zero_wire = np.array([1, 0], dtype=np.complex128)
            factors = tuple(matrix[:, 0].numpy() for matrix in matrices) + (
                zero_wire,
            ) * len(idle)
        else:
            groups, left = partition.groups, partition.left
            factors = _wide_component_states(matrices, qubits, groups)

        def make_table(
            indices: tuple[int, ...],
        ) -> tuple[torch.Tensor, tuple[int, ...]]:
            table = _device_vector(_product_vector(factors[i] for i in indices), device)
            wires = tuple(wire for i in indices for wire in groups[i])
            return table, wires

        lhs, left_wires = make_table(tuple(i for i in range(len(groups)) if i in left))
        rhs, right_wires = make_table(
            tuple(i for i in range(len(groups)) if i not in left)
        )
    product = _IndexedProduct(function, lhs, rhs, left_wires, right_wires)
    return _materialize_indexed_product(product, n_qubits, left_wires, right_wires)


def try_finish_indexed_product(
    product: ProductPrefix | None,
    n_qubits: int,
    matrix: torch.Tensor,
    qubits: tuple[int, ...],
) -> torch.Tensor | None:
    """Apply the last precomposed region before expanding uniform spectators."""
    if (
        not isinstance(product, _IndexedProduct)
        or len(qubits) != 3
        or tuple(sorted(set(qubits))) != qubits
        or matrix.shape != (8, 8)
        or matrix.device != product.left.device
        or matrix.dtype != torch.complex64
        or not matrix.is_contiguous()
        or matrix.is_conj()
        or matrix.is_neg()
        or matrix.requires_grad
    ):
        return None
    active = tuple(sorted(set(product.left_wires + product.right_wires + qubits)))
    width = len(active)
    if width > _MAX_COMPACT_OUTPUT_WIRES or width > n_qubits - 3:
        return None

    from ...kernels.triton.statevector.runtime_tile_aot import (
        launch_inplace_tile_aot,
        launch_product_expansion_aot,
        product_expansion_aot_function,
        runtime_tile_aot_function,
    )

    local = {wire: index for index, wire in enumerate(active)}
    bits = tuple(width - 1 - local[wire] for wire in reversed(qubits))
    kind: Literal["inplace", "inplace-strided"] = (
        "inplace-strided" if bits[0] >= 3 else "inplace"
    )
    function = runtime_tile_aot_function(matrix.device, 3, kind=kind)
    if function is None:
        return None
    compact = _materialize_indexed_product(
        product,
        width,
        tuple(local[wire] for wire in product.left_wires),
        tuple(local[wire] for wire in product.right_wires),
    )
    # The compact buffer belongs to this call and cannot alias the matrix.
    matrix.record_stream(
        torch.get_device_module(matrix.device).current_stream(matrix.device)
    )
    launch_inplace_tile_aot(
        function, compact, matrix, bits, compact.numel() // 512, kind=kind
    )
    expansion = product_expansion_aot_function(matrix.device)
    if expansion is not None:
        index_map = _indexed_product_map(n_qubits, active, (), matrix.device)
        return launch_product_expansion_aot(expansion, compact, index_map, n_qubits)
    shape = tuple(2 if wire in local else 1 for wire in range(n_qubits))
    return materialize_product_prefix(
        _ExpandedSubsystem(compact, shape), n_qubits, str(matrix.device)
    )


def materialize_product_prefix(
    prefix: ProductPrefix, n_qubits: int, device: str
) -> torch.Tensor:
    """Write the complete state from its compact initialization."""
    if isinstance(prefix, complex):
        return torch.full(
            (1, 1 << n_qubits), prefix, dtype=torch.complex64, device=device
        )
    if isinstance(prefix, _ExpandedSubsystem):
        expanded = prefix.amplitudes.view(prefix.shape).expand((2,) * n_qubits)
        # Even a fully active compact state must not expose the cached tensor.
        owned = expanded.clone() if expanded.is_contiguous() else expanded.contiguous()
        return owned.view(1, -1)
    if isinstance(prefix, _IndexedProduct):
        return _materialize_indexed_product(
            prefix, n_qubits, prefix.left_wires, prefix.right_wires
        )
    left, right = prefix
    return (left[:, None] * right[None, :]).reshape(1, -1)
