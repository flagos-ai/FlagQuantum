"""Compare packed routes with restored placement and phase-aware costs."""

from __future__ import annotations

from math import fsum, remainder, tau

from ..topology.coupling import CouplingMap

_Operand = tuple[str, tuple[int, ...], tuple[float, ...]]
_Word = tuple[_Operand, ...]
_PackedRoute = tuple[bytes, list[int], float]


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
        (
            (name, wires[::-1], angles)
            if name in {"rxx", "ryy"} and counts[tuple(sorted(wires))] > 1
            else (name, wires, angles)
        )
        for name, wires, angles in word
    )


def _packed_cost(
    word: bytes, width: int, *, scalar: float | None = None
) -> tuple[int, int, int]:
    from .._rust import packed_cost

    extra = None if scalar is None else (2 if remainder(scalar, tau) else 0)
    score: tuple[int, int, int] = packed_cost(word, width, extra)
    return score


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


def _finish_closed(
    graph: CouplingMap,
    topology: object,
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

    width = graph.n_qubits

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
        if score >= best or score[1] > best[1] or (limit_length and score[2] > best[2]):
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
            extra = compile_sx_cx_word(width, topology, direct, seed, 20, True)
            if extra is not None:
                gates, mapping, scalar = extra
                improve(cancel(bytes(gates)), mapping, scalar)
    rotation_routes = []
    chain = None
    if raw is not None:
        try:
            if width == 6 and len(graph.edges) == 5 and 24 <= len(raw) <= 64:
                from .._rust import chain_routes

                alternatives, exact, option = chain_routes(topology, seed, raw)
                chain = (exact, option)
            else:
                alternatives = consolidated_routes(topology, seed, raw)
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
    if original is not None and 4 <= width <= 6 and len(graph.edges) == width - 1:
        from .._rust import exact_path_word

        exact = chain[0] if chain is not None else exact_path_word(topology, original)
        if exact is not None:
            gates, mapping, scalar = exact
            won = improve(cancel(bytes(gates)), mapping, scalar, limit_length=True)
            if not won and width > 4:
                if chain is not None:
                    option = chain[1]
                elif (alternate := _reverse_repeated_products(original)) is not None:
                    option = compile_sx_cx_word(
                        width, topology, alternate, seed, 8, True
                    )
                else:
                    option = None
                if option is not None:
                    gates, mapping, scalar = option
                    improve(cancel(bytes(gates)), mapping, scalar, limit_length=True)

    scheduled = compact_schedule(topology, packed, 2 if remainder(angle, tau) else 0)
    if scheduled is not None:
        packed = bytes(scheduled)
    if (
        original is not None
        and 4 <= width <= 8
        and len(graph.edges) * 2 < width * (width - 1)
    ):
        from .._rust import layout_word

        ceiling = _packed_cost(packed, width, scalar=angle)[0]
        refined = layout_word(topology, original, seed, ceiling)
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

        rotation_routes.extend(short_product_routes(topology, seed, product_word))
    for (gates, mapping, scalar), phases in rotation_routes:
        scalar += fsum(phases)
        candidate = cancel(bytes(gates))
        scheduled = compact_schedule(
            topology, candidate, 2 if remainder(scalar, tau) else 0
        )
        if scheduled is not None:
            candidate = bytes(scheduled)
        improve(candidate, mapping, scalar, limit_length=True)
    if 3 <= width <= 8 and len(graph.edges) * 2 < width * (width - 1):
        moved = compact_swaps(topology, packed, 2 if remainder(angle, tau) else 0)
        if moved is not None:
            packed = bytes(moved)
    optimized = optimize_level_two(topology, packed, angle)
    if optimized is not None:
        gates, scalar = optimized
        improve(bytes(gates), placement, scalar, limit_length=True)
    prepared = None
    reflection_ceiling: int | None = None
    retry: tuple[tuple[int, int, int], tuple[bytes, float] | None] | None = None
    if (
        original is not None
        and 3 <= width <= 8
        and len(graph.edges) * 2 < width * (width - 1)
    ):
        from .._rust import restored_placement

        ceiling, depth, size = _packed_cost(packed, width, scalar=angle)
        if fold_phase and 4 <= width <= 6 and len(original) <= 25:
            reflection_ceiling = ceiling
        if (
            reflection_ceiling is not None
            and width == 4
            and len(graph.edges) == 3
            and 12 <= ceiling < 16
            and len(original) >= 16
            and sum(op[0] in {"cz", "rxx", "ryy"} for op in original) >= 6
        ):
            from .._rust import placement_pair

            placed, prepared = placement_pair(
                topology, original, seed, (ceiling, depth, size)
            )
        else:
            placed = restored_placement(
                topology, original, seed, ceiling, (depth, size)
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
            and len(graph.edges) == width - 1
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
            topology,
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
                topology,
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
                topology, packed, bool(remainder(angle, tau))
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
                    topology,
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
                topology,
                original,
                seed,
                reflection_ceiling,
                (packed, bool(remainder(angle, tau))),
            )
            if reflected is not None:
                packed, angle = bytes(reflected[0]), reflected[1]
        if 4 <= width <= 6:
            from .._rust import resynthesize_schedule

            final = resynthesize_schedule(topology, packed, angle)
            if final is not None:
                packed, angle = bytes(final[0]), final[1]
            if original is None or len(original) > 64:
                return packed, placement, angle
            threshold = width * (width + 2)
            if len(original) <= 32:
                threshold = 10 if width == 4 else 4 * width
                if width == 4 and len(graph.edges) == 6 and len(original) <= 24:
                    threshold = 4
            if (
                (width == 4 and len(original) <= 16 and len(graph.edges) == 3)
                or packed[::17].count(b"C") >= threshold
            ) and placement == list(range(width)):
                from .._rust import retry_closed_route

                retried = retry_closed_route(
                    topology,
                    original,
                    seed,
                    (packed, bool(remainder(angle, tau))),
                )
                if retried is not None:
                    packed, angle = bytes(retried[0]), retried[1]
    return packed, placement, angle
