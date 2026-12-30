"""Bounded subtree search on binary contraction trees."""

import random
from functools import lru_cache
from math import exp

from flagquantum.simulation.tensor_network.models import DEFAULT_WRITE_WEIGHT

_Links = list[tuple[int, int]]


def _splits(subset: int) -> tuple[tuple[int, int], ...]:
    """Visit each unordered bipartition once, larger bit mask first."""
    parts = []
    left = (subset - 1) & subset
    while left > subset // 2:
        parts.append((left, subset ^ left))
        left = (left - 1) & subset
    return tuple(parts)


@lru_cache(maxsize=8)
def _groups(
    width: int,
) -> tuple[tuple[int, int, int, tuple[tuple[int, int], ...]], ...]:
    """Share subset order and child indices across all frontiers of one width."""
    return tuple(
        (group, rest, group ^ rest, _splits(group))
        for group in range(1, 1 << width)
        if (rest := group & (group - 1))
    )


@lru_cache(maxsize=512)
def _solve_frontier(frontier: tuple[int, ...], peak: int) -> tuple[int, int, bytes]:
    """Cache the optimum for ordered boundary masks, independent of tree IDs.

    Seven leaves give at most 127 nonempty subsets. A byte per split
    preserves tie order without retaining the full cost and boundary tables.
    """
    full = (1 << len(frontier)) - 1
    boundary = [0] * (full + 1)
    ranks = [0] * (full + 1)
    cost = [-1] * (full + 1)
    work = [0] * (full + 1)
    split = [0] * (full + 1)
    for i, mask in enumerate(frontier):
        boundary[1 << i] = mask
        ranks[1 << i] = mask.bit_count()
        cost[1 << i] = 0

    # A binary bond crossing the subset occurs once, an internal bond
    # occurs twice. The boundary therefore depends only on the subset.
    for group, rest, bit, partitions in _groups(len(frontier)):
        boundary[group] = boundary[rest] ^ boundary[bit]
        rank = ranks[group] = boundary[group].bit_count()
        size = 1 << rank
        if size > peak:
            continue
        # Every split writes the same output. Charge it only after finding
        # the cheapest feasible children, preserving the first equal split.
        best = -1
        for a, b in partitions:
            left = cost[a]
            if left < 0 or cost[b] < 0:
                continue
            # Twice the union rank equals both child ranks plus their XOR rank.
            products = 1 << ((ranks[a] + ranks[b] + rank) // 2)
            total = left + cost[b] + products
            if best < 0 or total < best:
                best = total
                work[group] = work[a] + work[b] + products
                split[group] = a
        if best >= 0:
            cost[group] = best + DEFAULT_WRITE_WEIGHT * size

    return cost[full], work[full], bytes(split)


def _rebuild(
    links: _Links,
    masks: list[int],
    leaves: list[int],
    branch: list[int],
    peak: int,
    old_work: int,
    old_writes: int,
) -> bool:
    """Solve one frontier exactly for weighted cost under the peak bound."""
    frontier = tuple(masks[i] for i in leaves)
    cost, work, split = _solve_frontier(frontier, peak)
    # Different branches with the same frontier have different incumbent
    # costs. Recheck all three limits even when reusing a solution.
    if (
        cost < 0
        or cost >= old_work + DEFAULT_WRITE_WEIGHT * old_writes
        or work > old_work
        or cost - work > DEFAULT_WRITE_WEIGHT * old_writes
    ):
        return False

    # Reuse the root ID so every ancestor retains its original boundary.
    available = iter(branch)

    def emit(group: int) -> int:
        left = split[group]
        if not left:
            return leaves[group.bit_length() - 1]
        index = next(available)
        x, y = emit(left), emit(group ^ left)
        links[index] = (x, y)
        masks[index] = masks[x] ^ masks[y]
        return index

    emit(len(split) - 1)
    return True


def refine_subtrees(links: _Links, masks: list[int], n: int, peak: int) -> bool:
    """Improve expensive regions in place with at most 3 x 60 seven-leaf solves."""

    def products(i: int) -> int:
        x, y = links[i]
        return 1 << (masks[x] | masks[y]).bit_count()

    def writes(i: int) -> int:
        return 1 << masks[i].bit_count()

    def score(i: int) -> int:
        return products(i) + DEFAULT_WRITE_WEIGHT * writes(i)

    improved = False
    for _ in range(3):
        changed = False
        roots = sorted(
            (i for i in range(n, len(links)) if score(i) >= 65536),
            key=score,
            reverse=True,
        )
        for root in roots[:60]:
            leaves = [root]
            branch = []
            while len(leaves) < 7:
                node = max((i for i in leaves if i >= n), key=score, default=-1)
                if node < 0:
                    break
                branch.append(node)
                leaves.remove(node)
                leaves.extend(links[node])
            if len(leaves) >= 4:
                changed |= _rebuild(
                    links,
                    masks,
                    leaves,
                    branch,
                    peak,
                    sum(map(products, branch)),
                    sum(map(writes, branch)),
                )
        if not changed:
            break
        improved = True
    return improved


def _shuffle_roots(
    order: list[int], draws: list[tuple[int, int]], rng: random.Random
) -> None:
    """Reuse Fisher-Yates draw widths without changing the seeded search."""
    draw = rng.getrandbits
    for i, bits in draws:
        j = draw(bits)
        while j > i:
            j = draw(bits)
        order[i], order[j] = order[j], order[i]


def anneal_tree(
    links: _Links,
    masks: list[int],
    n: int,
    seed: int,
    *,
    write_weight: int = DEFAULT_WRITE_WEIGHT,
) -> _Links:
    """Explore rotations beyond a local minimum on a private binary tree.

    Rotating ((a, b), y) to ((a, y), b) changes only two products.
    The root boundary and all ancestor scores stay unchanged. The caller
    projects the best unsliced tree and checks its actual replay budget.
    """
    rng = random.Random(seed)
    ranks = [mask.bit_count() for mask in masks]
    order = list(range(n, len(links)))

    def score(a: int, b: int, out: int) -> int:
        return (1 << ((ranks[a] + ranks[b] + out) // 2)) + (write_weight << out)

    best = links.copy()
    scores = [0] * n + [score(*links[i], ranks[i]) for i in order]
    lowest = sum(scores)
    total = lowest
    # Match Random.shuffle even at powers of two, where drawing one
    # fewer bit would shift the random stream for every later rotation.
    draws = [(i, (i + 1).bit_length()) for i in range(len(order) - 1, 0, -1)]
    # For roots whose three ranks are small, only a pair of internal
    # children consumes randomness. Preserve that draw even when skipped.
    draw = rng.random

    def action_for(i: int) -> int:
        """Skip (0), consume a draw (1), or try a rotation (2)."""
        a, b = links[i]
        if a < n and b < n:
            return 0
        if ranks[i] < 8 and ranks[a] < 8 and ranks[b] < 8:
            return int(a >= n and b >= n)
        return 2

    actions = [0] * n + [action_for(i) for i in order]
    passes = 80
    for step in range(passes):
        temperature = 0.8 * (1 - step / passes) ** 2
        _shuffle_roots(order, draws, rng)
        for root in order:
            action = actions[root]
            if action < 2:
                if action:
                    draw()
                continue
            x, y = links[root]
            if x < n or (y >= n and draw() < 0.5):
                x, y = y, x
            a, b = links[x]
            if draw() < 0.5:
                a, b = b, a
            old = scores[x] + scores[root]
            mask = masks[a] ^ masks[y]
            mid = mask.bit_count()
            child_score = score(a, y, mid)
            root_score = (1 << ((mid + ranks[b] + ranks[root]) // 2)) + (
                write_weight << ranks[root]
            )
            new = child_score + root_score
            # Use relative cost so large and small subtrees can both move.
            if new > old and draw() >= exp((1 - new / old) / temperature):
                continue
            links[root], links[x] = (x, b), (a, y)
            masks[x], ranks[x] = mask, mid
            # Only these two nodes changed. Keep the exact integer sum.
            scores[x], scores[root] = child_score, root_score
            total += new - old
            # The root boundary is unchanged, so its parent stays valid.
            actions[x] = action_for(x)
            actions[root] = action_for(root)
        if total < lowest:
            best, lowest = links.copy(), total
    return best
