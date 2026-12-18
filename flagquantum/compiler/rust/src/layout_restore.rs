//! Bounded exact improvement to an existing layout-restoration plan.

use super::sabre::Edge;
use super::static_pipeline::Layout;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

// Four bits per physical token, as in native_pipeline's restoration search.
pub(super) const MAX_EXACT_WIDTH: usize = 16;
const MAX_SEARCH_STATES: usize = 4096;

pub(super) fn lower_bound(physical_to_logical: &[usize], distance: &[Vec<usize>]) -> usize {
    physical_to_logical
        .iter()
        .enumerate()
        .map(|(physical, &logical)| distance[physical][logical])
        .sum::<usize>()
        .div_ceil(2)
}

/// Improve a known legal restoration. A bound on explored states also bounds
/// work on awkward topologies. A failed search leaves the known plan valid.
pub(super) fn shorter_restore(
    physical_to_logical: &[usize],
    edges: &[Edge],
    distance: &[Vec<usize>],
    incumbent: usize,
) -> Option<Vec<Edge>> {
    let width = physical_to_logical.len();
    if width > MAX_EXACT_WIDTH || lower_bound(physical_to_logical, distance) >= incumbent {
        return None;
    }
    let pack = |wires: &[usize]| {
        wires
            .iter()
            .enumerate()
            .fold(0_u64, |state, (slot, &wire)| {
                state | (wire as u64) << (slot * 4)
            })
    };
    let identity = pack(&(0..width).collect::<Vec<_>>());
    let start = pack(physical_to_logical);
    let token = |state: u64, slot: usize| ((state >> (slot * 4)) & 15) as usize;
    let potential = |state| {
        (0..width)
            .map(|slot| distance[slot][token(state, slot)])
            .sum::<usize>()
    };
    // The sign of a permutation toggles on each transposition. Round
    // the strict cutoff down to the last attainable solution length.
    let odd = physical_to_logical.iter().enumerate().fold(0, |p, (i, x)| {
        p ^ (physical_to_logical[..i].iter().filter(|y| *y > x).count() & 1)
    });
    let incumbent = incumbent - usize::from(incumbent % 2 == odd);
    let mut agenda = BinaryHeap::new();
    // Break equal-f ties toward smaller remaining lower bound, then by state.
    let estimate = potential(start).div_ceil(2);
    if estimate >= incumbent {
        return None;
    }
    agenda.push(Reverse((estimate, estimate, start)));
    let mut path = HashMap::with_capacity(if width >= 12 { MAX_SEARCH_STATES } else { 64 });
    path.insert(start, (0, start, (0, 0)));
    while let Some(Reverse((total, heuristic, state))) = agenda.pop() {
        let steps = total - heuristic;
        if path[&state].0 != steps {
            continue;
        }
        if state == identity {
            let mut at = state;
            let mut solution = Vec::with_capacity(steps);
            while at != start {
                let (_, parent, edge) = path[&at];
                solution.push(edge);
                at = parent;
            }
            solution.reverse();
            return Some(solution);
        }
        if path.len() >= MAX_SEARCH_STATES {
            return None;
        }
        let current = potential(state);
        for &(a, b) in edges {
            let (first, second) = (token(state, a), token(state, b));
            let affected = (first ^ second) as u64;
            let next = state ^ (affected << (4 * a)) ^ (affected << (4 * b));
            let next_steps = steps + 1;
            let next_h = (current - distance[a][first] - distance[b][second]
                + distance[a][second]
                + distance[b][first])
                .div_ceil(2);
            let future = next_steps + next_h;
            if future >= incumbent {
                continue;
            }
            let record = path.entry(next).or_insert((usize::MAX, 0, (0, 0)));
            if record.0 <= next_steps {
                continue;
            }
            *record = (next_steps, state, (a, b));
            agenda.push(Reverse((future, next_h, next)));
        }
    }
    None
}

// Follow downhill edges for the token occupying each vertex. A cycle
// can advance every token in it with k-1 exchanges. At a fixed point
// displace the home token by one edge to unblock the preceding token.
// The incumbent limits even an unproductive walk.
pub(super) fn cycle_restore(
    layout: &mut Layout,
    graph: &[Vec<usize>],
    distance: &[Vec<usize>],
    reverse: bool,
    budget: usize,
) -> Option<Vec<Edge>> {
    let width = graph.len();
    let mut path = Vec::with_capacity(width);
    let mut pos = vec![width; width];
    let mut swaps = Vec::new();
    let mut cursor = 0;
    while let Some(q) = (0..width)
        .map(|i| (cursor + i) % width)
        .find(|&q| layout.logical[q] != q)
    {
        if swaps.len() >= budget {
            return None;
        }
        path.clear();
        pos.fill(width);
        let mut at = q;
        loop {
            pos[at] = path.len();
            path.push(at);
            let token = layout.logical[at];
            if token == at {
                let from = path[path.len() - 2];
                let edge = (from.min(at), from.max(at));
                layout.swap(edge);
                swaps.push(edge);
                break;
            }
            let closer = |&&v: &&usize| distance[v][token] < distance[at][token];
            let next = if reverse {
                graph[at].iter().rev().find(closer)
            } else {
                graph[at].iter().find(closer)
            }?;
            if pos[*next] != width {
                for pair in path[pos[*next]..].windows(2).rev() {
                    let edge = (pair[0].min(pair[1]), pair[0].max(pair[1]));
                    layout.swap(edge);
                    swaps.push(edge);
                }
                break;
            }
            at = *next;
        }
        cursor = (q + 1) % width;
    }
    (swaps.len() <= budget).then_some(swaps)
}

/// Convert logical-to-physical placement into the search's slot-indexed tokens.
#[pyo3::pyfunction]
pub(super) fn restore_static_layout(
    placement: Vec<usize>,
    edges: Vec<Edge>,
    incumbent: usize,
) -> pyo3::PyResult<Option<Vec<Edge>>> {
    let width = placement.len();
    if width > MAX_EXACT_WIDTH || incumbent < 2 {
        return Ok(None);
    }
    let mut tokens = vec![width; width];
    for (logical, &slot) in placement.iter().enumerate() {
        if slot >= width || tokens[slot] != width {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid output layout",
            ));
        }
        tokens[slot] = logical;
    }
    let graph = crate::static_pipeline::checked_graph(width, edges.clone())?;
    let distance = crate::static_pipeline::distances(&graph);
    if tokens
        .iter()
        .enumerate()
        .any(|(slot, &token)| distance[slot][token] == usize::MAX)
    {
        return Ok(None);
    }
    Ok(shorter_restore(&tokens, &edges, &distance, incumbent))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_pipeline::distances;

    #[test]
    fn cycle_restoration_moves_tokens_downhill_and_obeys_budget() {
        let graph = vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]];
        let distance = distances(&graph);
        let mut start = Layout::identity(4);
        for edge in [(0, 1), (1, 2), (2, 3)] {
            start.swap(edge);
        }
        for reverse in [false, true] {
            let mut layout = start.clone();
            assert!(cycle_restore(&mut layout, &graph, &distance, reverse, 2).is_none());
            let plan = cycle_restore(&mut start.clone(), &graph, &distance, reverse, 3).unwrap();
            let mut check = start.clone();
            for edge in plan {
                assert!(graph[edge.0].contains(&edge.1));
                check.swap(edge);
            }
            assert_eq!(check.logical, vec![0, 1, 2, 3]);
        }
    }

    #[test]
    fn finds_shortest_restoration_within_incumbent() {
        let edges = [
            (0, 1),
            (0, 4),
            (1, 2),
            (1, 5),
            (2, 3),
            (2, 6),
            (3, 7),
            (4, 5),
            (5, 6),
            (6, 7),
        ];
        let mut graph = vec![Vec::new(); 8];
        for (a, b) in edges {
            graph[a].push(b);
            graph[b].push(a);
        }
        let mut tokens = [4, 3, 2, 1, 5, 6, 7, 0];
        let distance = distances(&graph);
        let best = shorter_restore(&tokens, &edges, &distance, 9).unwrap();
        assert_eq!(best.len(), 7);
        assert!(shorter_restore(&tokens, &edges, &distance, 7).is_none());
        for (a, b) in best {
            assert!(graph[a].contains(&b));
            tokens.swap(a, b);
        }
        assert_eq!(tokens, [0, 1, 2, 3, 4, 5, 6, 7]);
    }
}
