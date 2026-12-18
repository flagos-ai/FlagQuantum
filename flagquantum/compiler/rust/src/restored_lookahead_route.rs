//! Deterministic distance-decayed lookahead for restored target programs.

use super::sabre::{Edge, Route};
use super::static_pipeline::{distances, Layout};
use std::collections::HashSet;

const LOOKAHEAD_OPERATIONS: usize = 20;
const LOOKAHEAD_DECAY: f64 = 0.9;
const LOOKAHEAD_WEIGHT: f64 = 0.5;

struct Successors {
    ranges: Vec<std::ops::Range<usize>>,
    children: Vec<usize>,
}

impl Successors {
    fn of(&self, index: usize) -> &[usize] {
        &self.children[self.ranges[index].clone()]
    }
}

fn dependencies(width: usize, wires: &[Vec<usize>]) -> (Successors, Vec<usize>) {
    // Each operand has at most one next use. Keep duplicate edges on
    // shared pairs so each incoming dependency is released exactly once.
    let mut successors = Successors {
        ranges: Vec::with_capacity(wires.len()),
        children: vec![0; wires.iter().map(Vec::len).sum()],
    };
    let mut offset = 0;
    let mut pending = vec![0; wires.len()];
    let mut previous: Vec<Option<usize>> = vec![None; width];
    for (index, operands) in wires.iter().enumerate() {
        successors.ranges.push(offset..offset);
        offset += operands.len();
        for &wire in operands {
            if let Some(parent) = previous[wire].replace(index) {
                let range = &mut successors.ranges[parent];
                successors.children[range.end] = index;
                range.end += 1;
                pending[index] += 1;
            }
        }
    }
    (successors, pending)
}

#[derive(Default)]
struct Horizon {
    seen: Vec<bool>,
    queue: Vec<usize>,
    extended: Vec<usize>,
}

impl Horizon {
    fn collect(&mut self, front: &[usize], wires: &[Vec<usize>], successors: &Successors) {
        self.seen.resize(wires.len(), false);
        self.seen.fill(false);
        self.queue.clear();
        self.extended.clear();
        self.queue.extend_from_slice(front);
        for &index in front {
            self.seen[index] = true;
        }
        // Append children in dependency order. The front seeds the BFS
        // but only its descendants contribute to the lookahead score.
        let mut cursor = 0;
        while cursor < self.queue.len() {
            let index = self.queue[cursor];
            if cursor >= front.len() && wires[index].len() == 2 {
                self.extended.push(index);
                if self.extended.len() == LOOKAHEAD_OPERATIONS {
                    break;
                }
            }
            for &child in successors.of(index) {
                if !std::mem::replace(&mut self.seen[child], true) {
                    self.queue.push(child);
                }
            }
            cursor += 1;
        }
    }
}

fn improve(
    graph: &[Vec<usize>],
    distance: &[Vec<usize>],
    wires: &[Vec<usize>],
    front: &[usize],
    extended: &[usize],
    layout: &Layout,
) -> Option<Edge> {
    let mut candidates: Vec<_> = front
        .iter()
        .flat_map(|&index| &wires[index])
        .map(|&logical| layout.physical[logical])
        .flat_map(|left| {
            graph[left]
                .iter()
                .map(move |&right| (left.min(right), left.max(right)))
        })
        .collect();
    // Equal scores must still select the lexicographically first edge.
    candidates.sort_unstable();
    candidates.dedup();
    let score = |(left, right)| {
        let shift = |wire| {
            let slot = layout.physical[wire];
            if slot == left {
                right
            } else if slot == right {
                left
            } else {
                slot
            }
        };
        let separation =
            |index: usize| distance[shift(wires[index][0])][shift(wires[index][1])] as f64;
        let front_cost = front.iter().copied().map(separation).sum::<f64>() / front.len() as f64;
        let mut future_cost = 0.0;
        let mut weight = 1.0;
        for &index in extended {
            future_cost += weight * separation(index);
            weight *= LOOKAHEAD_DECAY;
        }
        if extended.is_empty() {
            front_cost
        } else {
            front_cost + LOOKAHEAD_WEIGHT * future_cost / extended.len() as f64
        }
    };
    candidates
        .into_iter()
        .map(|edge| (edge, score(edge)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(edge, _)| edge)
}

pub(super) fn route(graph: &[Vec<usize>], wires: &[Vec<usize>], budget: usize) -> Option<Route> {
    let distance = distances(graph);
    if wires
        .iter()
        .any(|pair| matches!(pair.as_slice(), [a,b] if distance[*a][*b] == usize::MAX))
    {
        return None;
    }
    let (successors, mut pending) = dependencies(graph.len(), wires);
    let mut front: Vec<_> = (0..wires.len()).filter(|&i| pending[i] == 0).collect();
    let mut layout = Layout::identity(graph.len());
    let mut events = Vec::with_capacity(wires.len());
    let mut ready = Vec::new();
    let mut horizon = Horizon::default();
    let mut visited = HashSet::new();
    let mut swaps = Vec::new();
    while !front.is_empty() {
        let checkpoint = swaps.len();
        ready.clear();
        loop {
            ready.extend(
                front
                    .iter()
                    .copied()
                    .filter(|&i| match wires[i].as_slice() {
                        [a, b] => distance[layout.physical[*a]][layout.physical[*b]] == 1,
                        _ => true,
                    }),
            );
            if !ready.is_empty() {
                break;
            }
            // Only a blocked front needs a score. SWAPs change physical
            // distances, but the logical horizon is fixed until a gate runs.
            if swaps.len() == checkpoint {
                horizon.collect(&front, wires, &successors);
                visited.clear();
            }
            if swaps.len() - checkpoint >= graph.len() * 4
                || !visited.insert(layout.physical.clone())
            {
                for edge in swaps.drain(checkpoint..).rev() {
                    layout.swap(edge);
                }
                let &index = front.iter().min_by_key(|&&i| {
                    (
                        distance[layout.physical[wires[i][0]]][layout.physical[wires[i][1]]],
                        i,
                    )
                })?;
                let (mut left, mut right) = (
                    layout.physical[wires[index][0]],
                    layout.physical[wires[index][1]],
                );
                let required = distance[left][right] - 1;
                for _ in 0..required.div_ceil(2) {
                    let next = graph[left]
                        .iter()
                        .copied()
                        .find(|&n| distance[n][right] < distance[left][right])?;
                    swaps.push((left, next));
                    layout.swap((left, next));
                    left = next;
                }
                for _ in 0..required / 2 {
                    let next = graph[right]
                        .iter()
                        .copied()
                        .find(|&n| distance[left][n] < distance[left][right])?;
                    swaps.push((right, next));
                    layout.swap((right, next));
                    right = next;
                }
            } else {
                let edge = improve(graph, &distance, wires, &front, &horizon.extended, &layout)?;
                swaps.push(edge);
                layout.swap(edge);
            }
        }
        if swaps.len() > budget {
            return None;
        }
        events.extend(swaps[checkpoint..].iter().map(|&(a, b)| (None, vec![a, b])));
        for &index in &ready {
            front.retain(|&other| other != index);
            events.push((
                Some(index),
                wires[index]
                    .iter()
                    .map(|&wire| layout.physical[wire])
                    .collect(),
            ));
            for &child in successors.of(index) {
                pending[child] -= 1;
                if pending[child] == 0 {
                    front.push(child);
                }
            }
        }
    }
    Some((events, layout, swaps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_pairs_release_both_dependencies_in_source_order() {
        let wires = [vec![0, 1], vec![1, 0], vec![1], vec![0]];
        let (links, pending) = dependencies(2, &wires);
        assert_eq!(links.of(0), &[1, 1]);
        assert_eq!(links.of(1), &[2, 3]);
        assert_eq!(pending, [0, 2, 1, 1]);
    }

    #[test]
    fn horizon_reuses_storage_without_carrying_over_previous_fronts() {
        let wires = [vec![0, 1], vec![2], vec![0], vec![1, 2], vec![0, 1]];
        let (links, _) = dependencies(3, &wires);
        let mut horizon = Horizon::default();
        horizon.collect(&[0, 1], &wires, &links);
        assert_eq!(horizon.extended, [3, 4]);
        horizon.collect(&[3], &wires, &links);
        assert_eq!(horizon.extended, [4]);
        horizon.collect(&[4], &wires, &links);
        assert!(horizon.extended.is_empty());
    }

    #[test]
    fn ready_layers_do_not_consume_the_swap_budget() {
        let graph = [vec![1], vec![0, 2], vec![1]];
        let wires = [vec![0], vec![0, 1], vec![1, 2], vec![0, 2]];
        assert!(route(&graph, &wires, 0).is_none());
        let (events, _, swaps) = route(&graph, &wires, 1).unwrap();
        assert_eq!(swaps, [(0, 1)]);
        assert_eq!(events[3], (None, vec![0, 1]));
        assert_eq!(events[4], (Some(3), vec![1, 2]));
    }
}
