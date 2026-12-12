//! Bounded exact improvement to an existing layout-restoration plan.

use super::sabre::Edge;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const MAX_EXACT_WIDTH: usize = 8;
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
            .fold(0_u32, |state, (slot, &wire)| {
                state | (wire as u32) << (slot * 3)
            })
    };
    let identity = pack(&(0..width).collect::<Vec<_>>());
    let start = pack(physical_to_logical);
    let token = |state: u32, slot: usize| ((state >> (slot * 3)) & 7) as usize;
    let potential = |state| {
        (0..width)
            .map(|slot| distance[slot][token(state, slot)])
            .sum::<usize>()
    };
    let mut agenda = BinaryHeap::new();
    // Break equal-f ties toward smaller remaining lower bound, then by state.
    let estimate = potential(start).div_ceil(2);
    agenda.push(Reverse((estimate, estimate, start)));
    let mut path = HashMap::from([(start, (0, start, (0, 0)))]);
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
            let affected = (first ^ second) as u32;
            let next = state ^ (affected << (3 * a)) ^ (affected << (3 * b));
            let next_steps = steps + 1;
            let next_h = (current - distance[a][first] - distance[b][second]
                + distance[a][second]
                + distance[b][first])
                .div_ceil(2);
            let future = next_steps + next_h;
            if future >= incumbent
                || path
                    .get(&next)
                    .is_some_and(|&(known, _, _)| known <= next_steps)
            {
                continue;
            }
            path.insert(next, (next_steps, state, (a, b)));
            agenda.push(Reverse((future, next_h, next)));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::static_pipeline::distances;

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
