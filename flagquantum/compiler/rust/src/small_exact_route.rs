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
    // The exact search sees undirected interactions only. Save the
    // exchange plan, never the physical gates: opposite CX directions
    // and intervening local pulses must be replayed from the new input.
    type Plan = Vec<(usize, Edge)>;
    type Key = (Vec<Vec<usize>>, Vec<[usize; 2]>);
    thread_local! {
        static PLANS: std::cell::RefCell<std::collections::HashMap<Key,Plan>> = Default::default();
    }
    let key = (
        graph.to_vec(),
        interactions
            .iter()
            .map(|&[a, b]| [a.min(b), a.max(b)])
            .collect(),
    );
    if let Some(path) = PLANS.with(|plans| plans.borrow().get(&key).cloned()) {
        return (path.len() <= budget).then(|| replay(width, wires, path));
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
            let path = exchange_plan(&frontier, cursor);
            PLANS.with(|plans| {
                let mut plans = plans.borrow_mut();
                if plans.len() >= 32 {
                    plans.clear();
                }
                plans.insert(key, path.clone());
            });
            return Some(replay(width, wires, path));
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

/// Layouts on a line differ only by a permutation of its positions.
/// Cache transitions in path coordinates, independent of device labels.
struct LineLayout {
    adjacent: u64,
    swaps: [u16; MAX_WIDTH - 1],
}

fn line_layouts(width: usize) -> &'static [LineLayout] {
    use std::sync::OnceLock;
    static TABLES: [OnceLock<Vec<LineLayout>>; MAX_WIDTH + 1] =
        [const { OnceLock::new() }; MAX_WIDTH + 1];
    TABLES[width].get_or_init(|| {
        let identity = State {
            layout: (0..width).map(|wire| (wire as u32) << (3 * wire)).sum(),
            next: 0,
        };
        let mut ids = vec![u16::MAX; 1 << (3 * width)];
        ids[identity.layout as usize] = 0;
        let mut layouts = vec![identity];
        let mut table = Vec::new();
        while table.len() < layouts.len() {
            let state = layouts[table.len()];
            let mut adjacent = 0;
            let mut swaps = [0; MAX_WIDTH - 1];
            for (i, slot) in swaps.iter_mut().take(width - 1).enumerate() {
                let a = state.token(i);
                let b = state.token(i + 1);
                adjacent |= 1 << (a * MAX_WIDTH + b);
                adjacent |= 1 << (b * MAX_WIDTH + a);
                let next = state.swap((i, i + 1));
                let id = &mut ids[next.layout as usize];
                if *id == u16::MAX {
                    *id = layouts.len() as u16;
                    layouts.push(next);
                }
                *slot = *id;
            }
            table.push(LineLayout { adjacent, swaps });
        }
        table
    })
}

#[derive(Clone, Copy)]
struct Visit {
    layout: u16,
    parent: u16,
    edge: u8,
    next: u8,
}

/// The prefix at a fixed layout can increase at most 32 times. Including
/// the initial visits, at most 720 * 33 entries fit in a u16 parent index.
pub(super) fn path_route(graph: &[Vec<usize>], wires: &[Vec<usize>]) -> Option<(Route, Vec<Edge>)> {
    let width = graph.len();
    if !(2..=MAX_WIDTH).contains(&width) {
        return None;
    }
    let path = super::static_pipeline::path_order(graph)?;
    let mut rank = [0; MAX_WIDTH];
    for (i, &q) in path.iter().enumerate() {
        rank[q] = i;
    }
    let mut interactions = [0_u64; MAX_INTERACTIONS + 1];
    let mut count = 0;
    for w in wires {
        if let &[a, b] = w.as_slice() {
            if count == MAX_INTERACTIONS {
                return None;
            }
            interactions[count] = 1 << (rank[a].min(rank[b]) * MAX_WIDTH + rank[a].max(rank[b]));
            count += 1;
        }
    }
    // Retain the graph's edge order to preserve breadth-first tie breaking.
    let mut edges = Vec::with_capacity(width - 1);
    for (a, neighbors) in graph.iter().enumerate() {
        for &b in neighbors {
            if a < b {
                edges.push(((a, b), rank[a].min(rank[b])));
            }
        }
    }
    // Cache only the exchange plan. Physical labels and traversal order
    // both matter for BFS tie breaking. The zero suffix distinguishes
    // different lengths, since every interaction has exactly one bit.
    // Replaying the plan binds current directions and local gates afresh.
    type Key = (Vec<(Edge, usize)>, [u64; MAX_INTERACTIONS + 1]);
    type Plan = Vec<(usize, Edge)>;
    static PLANS: std::sync::Mutex<std::collections::VecDeque<(Key, Plan)>> =
        std::sync::Mutex::new(std::collections::VecDeque::new());
    let reuse = width == MAX_WIDTH;
    let key = (edges, interactions);
    if reuse {
        let cached = PLANS.try_lock().ok().and_then(|plans| {
            plans
                .iter()
                .rev()
                .find(|(k, _)| k == &key)
                .map(|(_, plan)| plan.clone())
        });
        if let Some(moves) = cached {
            return Some(replay(width, wires, moves));
        }
    }
    let (edges, interactions) = (&key.0, &key.1);
    let table = line_layouts(width);
    let advance = |id: usize, mut next: u8| {
        while interactions[next as usize] & table[id].adjacent != 0 {
            next += 1;
        }
        next
    };
    let start = advance(0, 0);
    let mut prefix = [0_u8; 720];
    prefix[0] = start + 1;
    let mut queue = Vec::with_capacity(table.len());
    queue.push(Visit {
        layout: 0,
        parent: 0,
        edge: 0,
        next: start,
    });
    let mut cursor = 0;
    while let Some(&node) = queue.get(cursor) {
        if node.layout == 0 && node.next as usize == count {
            let mut moves = Vec::new();
            while cursor != 0 {
                let visit = queue[cursor];
                cursor = visit.parent as usize;
                moves.push((queue[cursor].next as usize, edges[visit.edge as usize].0));
            }
            if reuse {
                if let Ok(mut plans) = PLANS.try_lock() {
                    if plans.len() == 32 {
                        plans.pop_front();
                    }
                    plans.push_back((key, moves.clone()));
                }
            }
            return Some(replay(width, wires, moves));
        }
        for (i, &(_, pos)) in edges.iter().enumerate() {
            let layout = table[node.layout as usize].swaps[pos];
            let done = &mut prefix[layout as usize];
            // Earlier visits cost no more. They already ran all adjacent
            // gates, so no shorter prefix can advance beyond them here.
            if *done > node.next {
                continue;
            }
            let next = advance(layout as usize, node.next);
            *done = next + 1;
            queue.push(Visit {
                layout,
                parent: cursor as u16,
                edge: i as u8,
                next,
            });
        }
        cursor += 1;
    }
    None
}

fn exchange_plan(search: &[Node], mut cursor: usize) -> Vec<(usize, Edge)> {
    let mut path = Vec::new();
    while let Some((parent, edge)) = search[cursor].parent {
        path.push((search[parent].state.next, edge));
        cursor = parent;
    }
    path
}

fn replay(width: usize, wires: &[Vec<usize>], path: Vec<(usize, Edge)>) -> (Route, Vec<Edge>) {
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
    fn cached_line_plan_rebinds_local_gates_and_reversed_pairs() {
        let graph = vec![
            vec![1],
            vec![0, 2],
            vec![1, 3],
            vec![2, 4],
            vec![3, 5],
            vec![4],
        ];
        let first = vec![vec![0, 5], vec![1, 4]];
        let ((_, _, swaps), restore) = path_route(&graph, &first).unwrap();
        let second = vec![vec![3], vec![5, 0], vec![2], vec![4, 1], vec![0]];
        let ((events, _, next), tail) = path_route(&graph, &second).unwrap();
        assert_eq!((next, tail.clone()), (swaps, restore));
        let mut layout = Layout::identity(6);
        let mut count = 0;
        for (index, wires) in events {
            if let Some(i) = index {
                assert_eq!(i, count);
                let expected: Vec<_> = second[i].iter().map(|&q| layout.physical[q]).collect();
                assert_eq!(wires, expected);
                count += 1;
            } else {
                layout.swap((wires[0], wires[1]));
            }
        }
        for edge in tail {
            layout.swap(edge);
        }
        assert_eq!(count, second.len());
        assert_eq!(layout.physical, (0..6).collect::<Vec<_>>());
    }

    #[test]
    fn shared_exchange_plans_bind_topology_budget_and_current_operands() {
        let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let original = vec![vec![0, 3], vec![0, 3]];
        let changed = vec![vec![3, 0], vec![2], vec![3, 0]];
        let ((_, _, swaps), _) = route(&graph, &original, 4).unwrap();
        assert!(route(&graph, &changed, 3).is_none());
        let ((events, _, next), _) = route(&graph, &changed, 4).unwrap();
        assert_eq!(swaps, next);
        let mut layout = Layout::identity(4);
        let mut seen = 0;
        for (index, wires) in events {
            if let Some(i) = index {
                assert_eq!(i, seen);
                assert_eq!(
                    wires,
                    changed[i]
                        .iter()
                        .map(|&q| layout.physical[q])
                        .collect::<Vec<_>>()
                );
                seen += 1;
            } else {
                layout.swap((wires[0], wires[1]));
            }
        }
        assert_eq!(seen, changed.len());
        let ring = vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]];
        assert!(route(&ring, &changed, 0).unwrap().0 .2.is_empty());
    }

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

    #[test]
    fn dominant_prefix_preserves_closed_swap_count() {
        for width in 4..=6 {
            let mut graph = vec![Vec::new(); width];
            for a in 1..width {
                graph[a - 1].push(a);
                graph[a].push(a - 1);
            }
            for offset in 0..width {
                let wires: Vec<_> = (0..10)
                    .map(|j| {
                        let a = (j + offset) % width;
                        vec![a, (a + 1 + j % (width - 1)) % width]
                    })
                    .collect();
                let count =
                    |((_, _, forward), restore): (Route, Vec<Edge>)| forward.len() + restore.len();
                assert_eq!(
                    count(route(&graph, &wires, width * wires.len()).unwrap()),
                    count(path_route(&graph, &wires).unwrap())
                );
            }
        }
    }

    #[test]
    fn line_table_handles_relabeling_and_size_limits() {
        let graph = vec![vec![2, 3], vec![3], vec![0], vec![0, 1]];
        let wires = vec![vec![1, 2]; MAX_INTERACTIONS];
        let ((events, _, swaps), restore) = path_route(&graph, &wires).unwrap();
        assert_eq!(swaps.len() + restore.len(), 4);
        for (_, slots) in events {
            assert!(graph[slots[0]].contains(&slots[1]));
        }
        assert!(path_route(&graph, &vec![vec![1, 2]; MAX_INTERACTIONS + 1]).is_none());
        for width in 4..=6 {
            assert_eq!(line_layouts(width).len(), (1..=width).product::<usize>());
        }
    }
}
