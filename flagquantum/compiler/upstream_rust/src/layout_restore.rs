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
    let width = width as usize;
    if width > MAX_WIRES || incumbent < 2 {
        return Ok(None);
    }
    let graph = target.coupling_graph()?;
    let mut neighbors = vec![Vec::new(); width];
    for node in graph.node_indices() {
        let row = &mut neighbors[node.index()];
        row.extend(graph.neighbors(node).map(|neighbor| neighbor.index()));
        row.sort_unstable();
    }
    let edges: Vec<_> = neighbors
        .iter()
        .enumerate()
        .flat_map(|(left, row)| {
            row.iter()
                .filter(move |&&right| left < right)
                .map(move |&right| (left, right))
        })
        .collect();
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
    let mut initial = 0;
    let mut goal = 0;
    let mut remaining = 0;
    for (token, &slot) in layout.iter().enumerate() {
        let slot = slot as usize;
        let distance = distances[slot][token];
        if distance == usize::MAX {
            return Ok(None);
        }
        remaining += distance;
        initial |= (token as u64) << (4 * slot);
        goal |= (token as u64) << (4 * token);
    }
    if initial == goal {
        return Ok(Some(Vec::new()));
    }
    // An adjacent SWAP changes the total distance by at most two.
    if remaining.div_ceil(2) >= incumbent {
        return Ok(None);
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
            return Ok(Some(swaps));
        }
        expansions += 1;
        if expansions > MAX_EXPANSIONS {
            break;
        }
        for &(left, right) in &edges {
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
    Ok(None)
}
