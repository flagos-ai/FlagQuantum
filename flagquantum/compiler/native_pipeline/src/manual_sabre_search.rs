//! Bounded operand routing with one fixed end of the circuit.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use anyhow::{Result, ensure};
use qiskit_transpiler::target::Target;

const MAX_WIRES: usize = 6;
const MAX_INTERACTIONS: usize = u64::BITS as usize;
const MAX_EXPANSIONS: usize = 2048;
const DISTANCE_WEIGHT: usize = 4;

type Edge = (u32, u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct State {
    completed: u64,
    tokens: [u8; MAX_WIRES],
}

impl State {
    fn positions(&self) -> [usize; MAX_WIRES] {
        let mut positions = [0; MAX_WIRES];
        for (slot, &token) in self.tokens.iter().enumerate() {
            positions[token as usize] = slot;
        }
        positions
    }
}

struct Search {
    pairs: Vec<(u32, u32)>,
    wire_masks: [u64; MAX_WIRES],
    pair_masks: Vec<(usize, usize, u64)>,
    distances: [[usize; MAX_WIRES]; MAX_WIRES],
}

impl Search {
    // At a fixed placement it is safe to execute every ready local operation.
    // The remaining order on each logical wire is unchanged by that closure.
    fn close(&self, mut state: State) -> State {
        let position = state.positions();
        loop {
            let heads = self.wire_masks.map(|mask| {
                let pending = mask & !state.completed;
                pending & pending.wrapping_neg()
            });
            let mut placed = 0;
            for bit in heads {
                if bit != 0 {
                    let (a, b) = self.pairs[bit.trailing_zeros() as usize];
                    let (a, b) = (a as usize, b as usize);
                    if heads[a] == bit
                        && heads[b] == bit
                        && self.distances[position[a]][position[b]] == 1
                    {
                        placed |= bit;
                    }
                }
            }
            if placed == 0 {
                return state;
            }
            state.completed |= placed;
        }
    }

    fn lower_bound(&self, state: State) -> usize {
        let position = state.positions();
        self.pair_masks
            .iter()
            .filter(|&&(_, _, mask)| mask & !state.completed != 0)
            .map(|&(a, b, _)| self.distances[position[a]][position[b]] - 1)
            .max()
            .unwrap_or(0)
    }
}

pub fn search(
    target: &Target,
    width: u32,
    pairs: Vec<(u32, u32)>,
    incumbent: usize,
    identity_output: bool,
) -> Result<Option<Vec<Edge>>> {
    let width = width as usize;
    if !(2..=MAX_WIRES).contains(&width) || pairs.len() > MAX_INTERACTIONS || incumbent < 2 {
        return Ok(None);
    }
    let graph = target.coupling_graph()?;
    let mut edges = Vec::new();
    let mut distances = [[MAX_WIRES; MAX_WIRES]; MAX_WIRES];
    for a in graph.node_indices() {
        let left = a.index();
        distances[left][left] = 0;
        for b in graph.neighbors(a) {
            let right = b.index();
            distances[left][right] = 1;
            if left < right {
                edges.push((left as u32, right as u32));
            }
        }
    }
    edges.sort_unstable();
    for k in 0..width {
        for a in 0..width {
            for b in 0..width {
                distances[a][b] = distances[a][b].min(distances[a][k] + distances[k][b]);
            }
        }
    }

    let mut wire_masks = [0; MAX_WIRES];
    let mut masks = [[0_u64; MAX_WIRES]; MAX_WIRES];
    for (index, &(a, b)) in pairs.iter().enumerate() {
        let (a, b) = (a as usize, b as usize);
        ensure!(
            a < width && b < width && a != b,
            "invalid manual routing interaction"
        );
        let bit = 1_u64 << index;
        wire_masks[a] |= bit;
        wire_masks[b] |= bit;
        masks[a.min(b)][a.max(b)] |= bit;
    }
    let pair_masks = masks
        .iter()
        .enumerate()
        .flat_map(|(a, row)| {
            row.iter()
                .enumerate()
                .filter_map(move |(b, &mask)| (mask != 0).then_some((a, b, mask)))
        })
        .collect();
    let goal = (0..pairs.len()).fold(0, |mask, index| mask | (1_u64 << index));
    let search = Search {
        pairs,
        wire_masks,
        pair_masks,
        distances,
    };
    let start = [0, 1, 2, 3, 4, 5];
    let estimate = |state: State| {
        let interaction = search.lower_bound(state);
        if identity_output {
            let restore: usize = state.tokens[..width]
                .iter()
                .enumerate()
                .map(|(slot, &token)| search.distances[slot][token as usize])
                .sum();
            interaction.max(restore.div_ceil(2))
        } else {
            interaction
        }
    };
    let first = search.close(State {
        completed: 0,
        tokens: start,
    });
    let mut frontier = BinaryHeap::from([Reverse((
        DISTANCE_WEIGHT * estimate(first),
        Reverse(0),
        first,
    ))]);
    let mut visited: HashMap<State, (usize, Option<(State, Edge)>)> =
        HashMap::from([(first, (0, None))]);
    let mut expansions = 0;
    while let Some(Reverse((_, Reverse(depth), state))) = frontier.pop() {
        if visited[&state].0 != depth {
            continue;
        }
        if state.completed == goal && (!identity_output || state.tokens == start) {
            let mut path = Vec::with_capacity(depth);
            let mut cursor = state;
            while let Some((parent, edge)) = visited[&cursor].1 {
                path.push(edge);
                cursor = parent;
            }
            path.reverse();
            return Ok(Some(path));
        }
        if expansions == MAX_EXPANSIONS {
            break;
        }
        expansions += 1;
        for &edge in &edges {
            let mut next = state;
            next.tokens.swap(edge.0 as usize, edge.1 as usize);
            let next = search.close(next);
            let remaining = estimate(next);
            let length = depth + 1;
            if length + remaining >= incumbent
                || visited.get(&next).is_some_and(|record| record.0 <= length)
            {
                continue;
            }
            visited.insert(next, (length, Some((state, edge))));
            frontier.push(Reverse((
                length + DISTANCE_WEIGHT * remaining,
                Reverse(length),
                next,
            )));
        }
    }
    Ok(None)
}
