//! Deterministic distance-decayed lookahead for restored target programs.

use super::sabre::{Edge, Route};
use super::static_pipeline::{distances, Layout};
use std::collections::{BTreeSet, HashSet, VecDeque};

const LOOKAHEAD_OPERATIONS: usize = 20;
const LOOKAHEAD_DECAY: f64 = 0.9;
const LOOKAHEAD_WEIGHT: f64 = 0.5;

fn dependencies(width: usize, wires: &[Vec<usize>]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut successors = vec![Vec::new(); wires.len()];
    let mut pending = vec![0; wires.len()];
    let mut previous: Vec<Option<usize>> = vec![None; width];
    for (index, operands) in wires.iter().enumerate() {
        for &wire in operands {
            if let Some(parent) = previous[wire].replace(index) {
                successors[parent].push(index);
                pending[index] += 1;
            }
        }
    }
    (successors, pending)
}

fn lookahead(front: &[usize], wires: &[Vec<usize>], successors: &[Vec<usize>]) -> Vec<usize> {
    let mut seen = vec![false; wires.len()];
    for &index in front {
        seen[index] = true;
    }
    let mut queue = VecDeque::new();
    let mut extended = Vec::new();
    let mut visit = |index: usize, queue: &mut VecDeque<usize>| {
        for &child in &successors[index] {
            if !std::mem::replace(&mut seen[child], true) {
                queue.push_back(child);
            }
        }
    };
    for &index in front {
        visit(index, &mut queue);
    }
    while let Some(index) = queue.pop_front() {
        if wires[index].len() == 2 {
            extended.push(index);
            if extended.len() == LOOKAHEAD_OPERATIONS {
                break;
            }
        }
        visit(index, &mut queue);
    }
    extended
}

fn improve(
    graph: &[Vec<usize>],
    distance: &[Vec<usize>],
    wires: &[Vec<usize>],
    front: &[usize],
    extended: &[usize],
    layout: &Layout,
) -> Option<Edge> {
    let candidates: BTreeSet<_> = front
        .iter()
        .flat_map(|&index| &wires[index])
        .map(|&logical| layout.physical[logical])
        .flat_map(|left| {
            graph[left]
                .iter()
                .map(move |&right| (left.min(right), left.max(right)))
        })
        .collect();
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
    let mut events = Vec::new();
    let mut swaps = Vec::new();
    while !front.is_empty() {
        let checkpoint = swaps.len();
        let extended = lookahead(&front, wires, &successors);
        let mut visited = HashSet::new();
        let ready = loop {
            let ready: Vec<_> = front
                .iter()
                .copied()
                .filter(|&i| match wires[i].as_slice() {
                    [a, b] => distance[layout.physical[*a]][layout.physical[*b]] == 1,
                    _ => true,
                })
                .collect();
            if !ready.is_empty() {
                break ready;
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
                let edge = improve(graph, &distance, wires, &front, &extended, &layout)?;
                swaps.push(edge);
                layout.swap(edge);
            }
        };
        if swaps.len() > budget {
            return None;
        }
        events.extend(swaps[checkpoint..].iter().map(|&(a, b)| (None, vec![a, b])));
        for index in ready {
            front.retain(|&other| other != index);
            events.push((
                Some(index),
                wires[index]
                    .iter()
                    .map(|&wire| layout.physical[wire])
                    .collect(),
            ));
            for &child in &successors[index] {
                pending[child] -= 1;
                if pending[child] == 0 {
                    front.push(child);
                }
            }
        }
    }
    Some((events, layout, swaps))
}
