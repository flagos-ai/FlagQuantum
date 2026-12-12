//! Price SABRE trials by the SWAPs emitted by the manual compiler.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::Mutex;

use anyhow::{Result, ensure};
use qiskit_circuit::VirtualQubit;
use qiskit_circuit::nlayout::NLayout;
use qiskit_circuit::operations::Operation;
use qiskit_circuit::packed_instruction::PackedInstruction;
use qiskit_transpiler::passes::sabre::RoutingResult;
use qiskit_transpiler::target::Target;

use crate::layout_restore::SearchGraph;

pub type Orientation = (Vec<(u32, u32)>, Vec<bool>);

pub(crate) struct RestoredCost<'a> {
    width: u32,
    cost_ceiling: Option<usize>,
    fixed: Option<&'a [u32]>,
    orientation: Option<(HashSet<(u32, u32)>, Vec<bool>)>,
    parent: Vec<usize>,
    depth: Vec<usize>,
    leaves: Vec<usize>,
    search: Option<SearchGraph>,
    tree_costs: Mutex<HashMap<Vec<u32>, usize>>,
    search_costs: Mutex<HashMap<(Vec<u32>, usize), usize>>,
}

impl<'a> RestoredCost<'a> {
    pub fn new(
        target: &Target,
        width: u32,
        fixed: Option<&'a [u32]>,
        orientation: Option<Orientation>,
        instructions: usize,
        cost_ceiling: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            width != 0,
            "manual SABRE scoring requires a nonempty topology"
        );
        let graph = target.coupling_graph()?;
        let mut neighbors = vec![Vec::new(); width as usize];
        for node in graph.node_indices() {
            let row = &mut neighbors[node.index()];
            row.extend(graph.neighbors(node).map(|next| next.index()));
            row.sort_unstable();
        }
        if let Some((_, flags)) = &orientation {
            ensure!(
                flags.len() == instructions,
                "invalid manual SABRE direction flags"
            );
        }

        // Same spanning tree and leaf order as topology/layout_restore.py.
        let mut parent = vec![usize::MAX; width as usize];
        let mut depth = vec![0; width as usize];
        let mut degree = vec![0; width as usize];
        parent[0] = 0;
        let mut queue = VecDeque::from([0]);
        while let Some(node) = queue.pop_front() {
            for &next in &neighbors[node] {
                if parent[next] == usize::MAX {
                    parent[next] = node;
                    depth[next] = depth[node] + 1;
                    degree[node] += 1;
                    degree[next] += 1;
                    queue.push_back(next);
                }
            }
        }
        ensure!(
            parent.iter().all(|&node| node != usize::MAX),
            "manual SABRE scoring requires a connected topology"
        );
        let mut available: BinaryHeap<_> = degree
            .iter()
            .enumerate()
            .filter_map(|(node, &count)| (count <= 1).then_some(Reverse(node)))
            .collect();
        let mut leaves = Vec::with_capacity(width as usize);
        while let Some(Reverse(leaf)) = available.pop() {
            leaves.push(leaf);
            for &next in &neighbors[leaf] {
                if degree[next] > 0 && (parent[leaf] == next || parent[next] == leaf) {
                    degree[next] -= 1;
                    if degree[next] == 1 {
                        available.push(Reverse(next));
                    }
                }
            }
            degree[leaf] = 0;
        }

        Ok(Self {
            width,
            cost_ceiling,
            fixed,
            orientation: orientation.map(|(edges, flags)| (edges.into_iter().collect(), flags)),
            parent,
            depth,
            leaves,
            search: SearchGraph::new(&neighbors),
            tree_costs: Mutex::default(),
            search_costs: Mutex::default(),
        })
    }

    pub fn score(&self, trial: &RoutingResult<'_>) -> (usize, usize) {
        let forward = trial.swap_count();
        let ceiling = self.cost_ceiling.unwrap_or(usize::MAX);
        if forward >= ceiling {
            return (ceiling, usize::MAX);
        }
        let initial;
        let final_layout: Vec<u32>;
        if let Some(fixed) = self.fixed {
            initial = fixed.to_vec();
            final_layout = fixed
                .iter()
                .map(|&wire| Self::placed(&trial.final_layout, wire))
                .collect();
        } else {
            initial = (0..self.width)
                .map(|wire| Self::placed(&trial.initial_layout, wire))
                .collect();
            final_layout = (0..self.width)
                .map(|wire| Self::placed(&trial.final_layout, wire))
                .collect();
        }

        if let Some(search) = &self.search
            && search.lower_bound(&final_layout) >= ceiling - forward
        {
            return (ceiling, usize::MAX);
        }
        let upper = if forward == 0 {
            self.tree_cost(&final_layout)
        } else {
            self.tree_cost(&final_layout)
                .min(forward + self.tree_cost(&initial))
        };
        let restore = if let Some(search) = &self.search
            && upper > 1
        {
            let capped = upper.min(ceiling - forward);
            let key = (final_layout, capped);
            let known = self.search_costs.lock().unwrap().get(&key).copied();
            known.unwrap_or_else(|| {
                let best = search
                    .find_shorter(&key.0, capped)
                    .map_or(capped, |swaps| swaps.len());
                self.search_costs.lock().unwrap().insert(key, best);
                best
            })
        } else {
            upper
        };

        let direction_swaps = |instruction: &PackedInstruction, left: u32, right: u32| {
            let Some((edges, directed)) = &self.orientation else {
                return 0;
            };
            let index = instruction
                .label
                .as_ref()
                .and_then(|label| label.parse::<usize>().ok())
                .expect("manual SABRE source label");
            2 * usize::from(directed[index] && !edges.contains(&(left, right)))
        };
        let directions = self.orientation.as_ref().map_or(0, |_| {
            trial.two_qubit_placement_cost(|instruction, left, right| {
                direction_swaps(instruction, left.0, right.0)
            })
        });
        let count = forward + restore + directions;
        if count >= ceiling {
            return (ceiling, usize::MAX);
        }
        let depth = trial.routed_depth(1, |instruction, wires| {
            1 + match wires {
                [left, right] if !instruction.op.directive() => {
                    direction_swaps(instruction, left.0, right.0)
                }
                _ => 0,
            }
        });
        // Restoration can run in parallel on disjoint wires. Adding the
        // restore count gives an upper bound without replaying the search here.
        (count, depth + restore)
    }

    fn placed(layout: &NLayout, wire: u32) -> u32 {
        layout.virtual_to_physical(VirtualQubit(wire)).0
    }

    fn tree_cost(&self, layout: &[u32]) -> usize {
        if layout.iter().copied().eq(0..self.width) {
            return 0;
        }
        let known = self.tree_costs.lock().unwrap().get(layout).copied();
        if let Some(known) = known {
            return known;
        }
        let mut positions: Vec<_> = layout.iter().map(|&wire| wire as usize).collect();
        let mut tokens = vec![0; positions.len()];
        for (token, &position) in positions.iter().enumerate() {
            tokens[position] = token;
        }
        let mut cost = 0;
        let mut suffix = Vec::new();
        for &leaf in &self.leaves {
            let mut current = positions[leaf];
            let mut left = current;
            let mut right = leaf;
            while left != right {
                if self.depth[left] >= self.depth[right] {
                    let next = self.parent[left];
                    positions[tokens[next]] = left;
                    tokens.swap(left, next);
                    cost += 1;
                    left = next;
                    current = next;
                } else {
                    suffix.push(right);
                    right = self.parent[right];
                }
            }
            while let Some(next) = suffix.pop() {
                positions[tokens[next]] = current;
                tokens.swap(current, next);
                current = next;
                cost += 1;
            }
        }
        self.tree_costs
            .lock()
            .unwrap()
            .insert(layout.to_vec(), cost);
        cost
    }
}
