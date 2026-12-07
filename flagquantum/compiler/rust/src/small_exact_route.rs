//! Bounded optimal restored routing for one small fixed interaction order.

use super::sabre::{Edge, Route};
use super::static_pipeline::Layout;
use std::collections::HashSet;

const MAX_WIDTH: usize = 6;
const MAX_INTERACTIONS: usize = 32;

pub(super) fn admits(width: usize, interactions: usize) -> bool {
    width <= MAX_WIDTH && interactions <= MAX_INTERACTIONS
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct State {
    layout: u32,
    next: usize,
}

impl State {
    fn token(self, physical: usize) -> usize {
        ((self.layout >> (3 * physical)) & 7) as usize
    }

    fn advance(mut self, width: usize, links: &[u8], interactions: &[[usize; 2]]) -> Self {
        let mut physical = [0; MAX_WIDTH];
        for wire in 0..width {
            physical[self.token(wire)] = wire;
        }
        while let Some(&[left, right]) = interactions.get(self.next) {
            if links[physical[left]] & (1 << physical[right]) == 0 {
                break;
            }
            self.next += 1;
        }
        self
    }

    fn swap(self, (left, right): Edge) -> Self {
        let change = (self.token(left) ^ self.token(right)) as u32;
        Self {
            layout: self.layout ^ (change << (3 * left)) ^ (change << (3 * right)),
            next: self.next,
        }
    }
}

struct Node {
    state: State,
    swaps: usize,
    parent: Option<(usize, Edge)>,
}

pub(super) fn route(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    budget: usize,
) -> Option<(Route, Vec<Edge>)> {
    let width = graph.len();
    if width > MAX_WIDTH {
        return None;
    }
    let interactions: Vec<_> = wires
        .iter()
        .filter_map(|qubits| <[usize; 2]>::try_from(qubits.as_slice()).ok())
        .collect();
    if interactions.len() > MAX_INTERACTIONS {
        return None;
    }
    let identity: u32 = (0..width).map(|wire| (wire as u32) << (3 * wire)).sum();
    let mut links = vec![0_u8; width];
    let mut edges = Vec::new();
    for (left, neighbors) in graph.iter().enumerate() {
        for &right in neighbors {
            links[left] |= 1 << right;
            if left < right {
                edges.push((left, right));
            }
        }
    }
    let start = State {
        layout: identity,
        next: 0,
    }
    .advance(width, &links, &interactions);
    let goal = State {
        layout: identity,
        next: interactions.len(),
    };
    let mut seen = HashSet::from([start]);
    let mut frontier = vec![Node {
        state: start,
        swaps: 0,
        parent: None,
    }];
    let mut cursor = 0;
    while let Some(node) = frontier.get(cursor) {
        let Node { state, swaps, .. } = *node;
        if state == goal {
            return Some(materialize(width, wires, &frontier, cursor));
        }
        if swaps < budget {
            for &edge in &edges {
                // Executing a local interaction immediately is free and does
                // not change the layout. It cannot restrict later SWAPs.
                let next = state.swap(edge).advance(width, &links, &interactions);
                if seen.insert(next) {
                    frontier.push(Node {
                        state: next,
                        swaps: swaps + 1,
                        parent: Some((cursor, edge)),
                    });
                }
            }
        }
        cursor += 1;
    }
    None
}

fn materialize(
    width: usize,
    wires: &[Vec<usize>],
    search: &[Node],
    mut cursor: usize,
) -> (Route, Vec<Edge>) {
    let mut path = Vec::new();
    while let Some((parent, edge)) = search[cursor].parent {
        path.push((search[parent].state.next, edge));
        cursor = parent;
    }
    let mut moves = path.into_iter().rev().peekable();
    let mut layout = Layout::identity(width);
    let mut events = Vec::new();
    let mut forward = Vec::new();
    let mut interaction = 0;
    for (index, operands) in wires.iter().enumerate() {
        if operands.len() == 2 {
            while moves.peek().is_some_and(|&(next, _)| next == interaction) {
                let (_, edge) = moves.next().unwrap();
                layout.swap(edge);
                forward.push(edge);
                events.push((None, vec![edge.0, edge.1]));
            }
            interaction += 1;
        }
        events.push((
            Some(index),
            operands.iter().map(|&wire| layout.physical[wire]).collect(),
        ));
    }
    (
        (events, layout, forward),
        moves.map(|(_, edge)| edge).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_and_materializes_a_budgeted_closed_route() {
        let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let wires = vec![vec![3, 0], vec![0], vec![3, 0]];
        assert!(route(&graph, &wires, 3).is_none());
        let ((events, planned, forward), restore) = route(&graph, &wires, 4).unwrap();
        assert_eq!(forward.len(), 2);
        assert_eq!(restore.len(), 2);
        let mut layout = Layout::identity(4);
        let mut placed = 0;
        for (source, physical) in events {
            if let Some(index) = source {
                assert_eq!(index, placed);
                assert!(wires[index]
                    .iter()
                    .map(|&wire| layout.physical[wire])
                    .eq(physical.iter().copied()));
                if let [a, b] = physical.as_slice() {
                    assert!(graph[*a].contains(b));
                }
                placed += 1;
            } else {
                layout.swap((physical[0], physical[1]));
            }
        }
        assert_eq!(placed, wires.len());
        assert_eq!(layout.physical, planned.physical);
        for edge in restore {
            layout.swap(edge);
        }
        assert_eq!(layout.physical, [0, 1, 2, 3]);
    }
}
