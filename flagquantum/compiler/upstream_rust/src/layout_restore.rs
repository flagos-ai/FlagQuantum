//! Search for a shorter output restore on the target's actual coupling graph.

use anyhow::{Result, ensure};
use qiskit_transpiler::target::Target;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

// One four-bit physical slot per token, and a fixed per-plan work budget.
const MAX_WIRES: usize = 16;
const MAX_EXPANSIONS: usize = 1024;

type Swap = (u32, u32);

struct Visit {
    cost: usize,
    parent: Option<(u64, Swap)>,
}

pub fn find_shorter(
    target: &Target,
    width: u32,
    layout: &[u32],
    incumbent: usize,
) -> Result<Option<Vec<Swap>>> {
    let mut sorted = layout.to_vec();
    sorted.sort_unstable();
    ensure!(sorted.into_iter().eq(0..width), "invalid output layout");
    if width as usize > MAX_WIRES || incumbent < 2 {
        return Ok(None);
    }
    let graph = target.coupling_graph()?;
    let neighbors: Vec<Vec<_>> = (0..width)
        .map(|node| {
            graph
                .neighbors(node.into())
                .map(|neighbor| neighbor.index())
                .collect()
        })
        .collect();
    Ok(SearchGraph::new(&neighbors).and_then(|graph| graph.find_shorter(layout, incumbent)))
}

pub(crate) struct SearchGraph {
    edges: Vec<(usize, usize)>,
    distances: [[usize; MAX_WIRES]; MAX_WIRES],
}

impl SearchGraph {
    pub(crate) fn new(neighbors: &[Vec<usize>]) -> Option<Self> {
        let width = neighbors.len();
        if width > MAX_WIRES {
            return None;
        }
        let mut edges: Vec<_> = neighbors
            .iter()
            .enumerate()
            .flat_map(|(left, row)| {
                row.iter()
                    .filter(move |&&right| left < right)
                    .map(move |&right| (left, right))
            })
            .collect();
        edges.sort_unstable();
        let mut distances = [[usize::MAX; MAX_WIRES]; MAX_WIRES];
        for (start, row) in distances.iter_mut().enumerate().take(width) {
            row[start] = 0;
            let mut queue = VecDeque::from([start]);
            while let Some(current) = queue.pop_front() {
                for &next in &neighbors[current] {
                    if row[next] == usize::MAX {
                        row[next] = row[current] + 1;
                        queue.push_back(next);
                    }
                }
            }
        }
        Some(Self { edges, distances })
    }

    pub(crate) fn lower_bound(&self, placement: &[u32]) -> usize {
        placement
            .iter()
            .enumerate()
            .map(|(token, &slot)| self.distances[slot as usize][token])
            .sum::<usize>()
            .div_ceil(2)
    }

    pub(crate) fn find_shorter(&self, layout: &[u32], incumbent: usize) -> Option<Vec<Swap>> {
        if incumbent < 2 {
            return None;
        }
        let distances = &self.distances;
        let mut initial = 0;
        let mut goal = 0;
        let mut remaining = 0;
        for (token, &slot) in layout.iter().enumerate() {
            let slot = slot as usize;
            let distance = distances[slot][token];
            if distance == usize::MAX {
                return None;
            }
            remaining += distance;
            initial |= (token as u64) << (4 * slot);
            goal |= (token as u64) << (4 * token);
        }
        if initial == goal {
            return Some(Vec::new());
        }
        // An adjacent SWAP changes the total distance by at most two.
        if remaining.div_ceil(2) >= incumbent {
            return None;
        }
        let mut visited = HashMap::from([(
            initial,
            Visit {
                cost: 0,
                parent: None,
            },
        )]);
        let mut pending = BinaryHeap::from([Reverse((
            remaining.div_ceil(2),
            Reverse(0),
            initial,
            remaining,
        ))]);
        let mut expansions = 0;
        while let Some(Reverse((_, Reverse(cost), state, distance))) = pending.pop() {
            if visited[&state].cost != cost {
                continue;
            }
            if state == goal {
                let mut swaps = Vec::with_capacity(cost);
                let mut current = state;
                while let Some((previous, swap)) = visited[&current].parent {
                    swaps.push(swap);
                    current = previous;
                }
                swaps.reverse();
                return Some(swaps);
            }
            expansions += 1;
            if expansions > MAX_EXPANSIONS {
                break;
            }
            for &(left, right) in &self.edges {
                let token_left = ((state >> (4 * left)) & 15) as usize;
                let token_right = ((state >> (4 * right)) & 15) as usize;
                let next_distance =
                    distance - distances[left][token_left] - distances[right][token_right]
                        + distances[left][token_right]
                        + distances[right][token_left];
                let next_cost = cost + 1;
                let estimate = next_cost + next_distance.div_ceil(2);
                if estimate >= incumbent {
                    continue;
                }
                let changed = (token_left ^ token_right) as u64;
                let next = state ^ (changed << (4 * left)) ^ (changed << (4 * right));
                if visited
                    .get(&next)
                    .is_some_and(|previous| previous.cost <= next_cost)
                {
                    continue;
                }
                visited.insert(
                    next,
                    Visit {
                        cost: next_cost,
                        parent: Some((state, (left as u32, right as u32))),
                    },
                );
                pending.push(Reverse((estimate, Reverse(next_cost), next, next_distance)));
            }
        }
        None
    }
}
