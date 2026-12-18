//! Routing adapted from Qiskit 2.6.2's SABRE pass.
//! Upstream routing and interaction DAG: (C) Copyright IBM 2024.
//! Licensed under the Apache License, Version 2.0.
//! https://github.com/Qiskit/qiskit/tree/2.6.2/crates/transpiler/src/passes/sabre

use super::static_pipeline::{distances, restore_route, Layout};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::prelude::*;
use rand_pcg::Pcg64Mcg;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::ops::Range;

pub(super) type Edge = (usize, usize);
pub(super) type Event = (Option<usize>, Vec<usize>);
pub(super) type Route = (Vec<Event>, Layout, Vec<Edge>);
// The Boolean is absent for a predicate that reads one bit without testing
// one particular value. Such a predicate stays in its own block.
type ClassicalAccess = (Option<usize>, Option<(usize, Option<bool>)>);

fn dynamic_blocks(accesses: &[ClassicalAccess]) -> Vec<Range<usize>> {
    let mut blocks = Vec::new();
    let mut start = 0;
    while let Some(access) = accesses.get(start) {
        let mut end = start + 1;
        if matches!(access, (None, Some((_, Some(_))))) {
            while accesses.get(end) == Some(access) {
                end += 1;
            }
        }
        blocks.push(start..end);
        start = end;
    }
    blocks
}

#[derive(Default)]
struct Group {
    operations: Vec<usize>,
    pair: Option<[usize; 2]>,
    incoming: usize,
    successors: Vec<usize>,
}

struct Problem<'a> {
    graph: &'a [Vec<usize>],
    distance: super::static_pipeline::Distances,
    wires: &'a [Vec<usize>],
    groups: Vec<Group>,
    initial: Vec<usize>,
}

// Derive the same quantum-wire topological key as the upstream DAG while
// preserving each source instruction's index and ordered operands.
fn topological_order(width: usize, wires: &[Vec<usize>]) -> Vec<usize> {
    if width <= 64 && wires.iter().all(|w| matches!(w.len(), 1 | 2)) {
        return ready_order(wires);
    }
    heap_order(width, wires)
}

// Ready operations cannot share a wire. The first operand therefore
// determines their full lexicographic order, including reversed pairs.
// Keep both edges when the next gate touches both of its parent's wires.
fn ready_order(wires: &[Vec<usize>]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    let mut next = vec![[NONE; 2]; wires.len()];
    let mut pending = vec![0u8; wires.len()];
    let mut heads = [NONE; 64];
    for (i, w) in wires.iter().enumerate().rev() {
        for (slot, &q) in w.iter().enumerate() {
            let child = std::mem::replace(&mut heads[q], i);
            if child != NONE {
                pending[child] += 1;
                next[i][slot] = child;
            }
        }
    }
    let mut mask = 0u64;
    for (i, &n) in pending.iter().enumerate() {
        if n == 0 {
            mask |= 1 << wires[i][0];
        }
    }
    let mut order = Vec::with_capacity(wires.len());
    while mask != 0 {
        let i = heads[mask.trailing_zeros() as usize];
        mask &= mask - 1;
        order.push(i);
        for (slot, &q) in wires[i].iter().enumerate() {
            let child = next[i][slot];
            heads[q] = child;
            if child != NONE {
                pending[child] -= 1;
                if pending[child] == 0 {
                    mask |= 1 << wires[child][0];
                }
            }
        }
    }
    order
}

fn heap_order(width: usize, wires: &[Vec<usize>]) -> Vec<usize> {
    // Each operand has at most one successor per wire. Store its children
    // together without a heap allocation for every gate.
    let mut next = Vec::with_capacity(2 * wires.len());
    let mut children = Vec::<std::ops::Range<usize>>::with_capacity(wires.len());
    let mut incoming = vec![0; wires.len()];
    let mut tail: Vec<Option<usize>> = vec![None; width];
    let mut ready = BinaryHeap::new();
    for (index, qubits) in wires.iter().enumerate() {
        children.push(next.len()..next.len());
        next.resize(next.len() + qubits.len(), 0);
        for &qubit in qubits {
            if let Some(parent) = tail[qubit].replace(index) {
                next[children[parent].end] = index;
                children[parent].end += 1;
                incoming[index] += 1;
            }
        }
        if incoming[index] == 0 {
            ready.push(Reverse((qubits, index)));
        }
    }
    let mut result = Vec::with_capacity(wires.len());
    while let Some(Reverse((_, index))) = ready.pop() {
        result.push(index);
        for &child in &next[children[index].clone()] {
            incoming[child] -= 1;
            if incoming[child] == 0 {
                ready.push(Reverse((&wires[child], child)));
            }
        }
    }
    result
}

/// Specialization of Problem::with_distances for validated local gates
/// and adjacent pairs. A group owns at most two wire tails, hence at most
/// two outgoing edges. Store group members in source-indexed linked lists.
pub(super) fn adjacent_order(width: usize, wires: &[Vec<usize>]) -> Vec<usize> {
    const NONE: usize = usize::MAX;
    struct LocalGroup {
        first: usize,
        tail: usize,
        children: [usize; 2],
        pending: usize,
    }
    let mut groups: Vec<LocalGroup> = Vec::with_capacity(wires.len() / 2);
    let mut last = vec![NONE; width];
    let mut next = vec![NONE; wires.len()];
    let mut visit = VecDeque::new();
    let mut order = Vec::with_capacity(wires.len());
    for i in topological_order(width, wires) {
        let w = &wires[i];
        let a = last[w[0]];
        let b = last[*w.last().unwrap()];
        if a == b && a != NONE {
            next[groups[a].tail] = i;
            groups[a].tail = i;
        } else if w.len() == 1 {
            order.push(i);
        } else {
            let id = groups.len();
            let mut pending = 0;
            for parent in [a, b] {
                if parent == NONE {
                    continue;
                }
                let children = &mut groups[parent].children;
                let slot = usize::from(children[0] != NONE);
                debug_assert_eq!(children[slot], NONE);
                children[slot] = id;
                pending += 1;
            }
            if pending == 0 {
                visit.push_back(id);
            }
            last[w[0]] = id;
            last[w[1]] = id;
            groups.push(LocalGroup {
                first: i,
                tail: i,
                children: [NONE; 2],
                pending,
            });
        }
    }
    while let Some(id) = visit.pop_front() {
        let mut i = groups[id].first;
        while i != NONE {
            order.push(i);
            i = next[i];
        }
        // Match Problem::satisfy, which visits successors in reverse.
        for child in groups[id].children.into_iter().rev() {
            if child == NONE {
                continue;
            }
            groups[child].pending -= 1;
            if groups[child].pending == 0 {
                visit.push_back(child);
            }
        }
    }
    debug_assert_eq!(order.len(), wires.len());
    order
}

impl<'a> Problem<'a> {
    fn new(graph: &'a [Vec<usize>], wires: &'a [Vec<usize>]) -> Option<Self> {
        Self::with_distances(graph, wires, distances(graph))
    }

    fn with_distances(
        graph: &'a [Vec<usize>],
        wires: &'a [Vec<usize>],
        distance: super::static_pipeline::Distances,
    ) -> Option<Self> {
        let mut groups: Vec<Group> = Vec::new();
        let mut initial = Vec::new();
        let mut last: Vec<Option<usize>> = vec![None; graph.len()];
        for index in topological_order(graph.len(), wires) {
            let pair = <[usize; 2]>::try_from(wires[index].as_slice()).ok();
            if pair.is_some_and(|[a, b]| distance[a][b] == usize::MAX) {
                return None;
            }
            let parents = wires[index].iter().map(|&wire| last[wire]);
            if let Some(Some(parent)) = parents.clone().next() {
                if parents.clone().all(|node| node == Some(parent))
                    && (pair.is_none() || groups[parent].pair.is_some())
                {
                    groups[parent].operations.push(index);
                    continue;
                }
            }
            if pair.is_none() && parents.clone().all(|node| node.is_none()) {
                initial.push(index);
                continue;
            }
            let group = groups.len();
            let mut incoming = 0;
            for parent in parents.flatten() {
                groups[parent].successors.push(group);
                incoming += 1;
            }
            for &wire in &wires[index] {
                last[wire] = Some(group);
            }
            groups.push(Group {
                operations: vec![index],
                pair,
                incoming,
                successors: Vec::new(),
            });
        }
        Some(Self {
            graph,
            distance,
            wires,
            groups,
            initial,
        })
    }

    // A conditional gates its own branch and synchronizes its operands in the
    // outer DAG. Measurement and guard dependencies also cross quantum wires.
    fn with_classical_order(
        graph: &'a [Vec<usize>],
        wires: &'a [Vec<usize>],
        accesses: &[ClassicalAccess],
        blocks: &[Range<usize>],
    ) -> Option<Self> {
        let distance = distances(graph);
        let mut groups = Vec::<Group>::with_capacity(wires.len());
        let mut last_on_wire = vec![None; graph.len()];
        let mut last_writer = HashMap::<usize, usize>::new();
        let mut readers = HashMap::<usize, Vec<usize>>::new();
        for (index, block) in blocks.iter().enumerate() {
            let (write, guard) = accesses[block.start];
            let mut parents = Vec::new();
            for operands in &wires[block.clone()] {
                if let [a, b] = operands.as_slice() {
                    if distance[*a][*b] == usize::MAX {
                        return None;
                    }
                }
                parents.extend(operands.iter().filter_map(|&wire| {
                    last_on_wire[wire]
                        .replace(index)
                        .filter(|&parent| parent != index)
                }));
            }
            if let Some((bit, _)) = guard {
                parents.push(*last_writer.get(&bit)?);
                readers.entry(bit).or_default().push(index);
            }
            if let Some(bit) = write {
                parents.extend(last_writer.insert(bit, index));
                parents.extend(readers.remove(&bit).into_iter().flatten());
            }
            parents.sort_unstable();
            parents.dedup();
            for &parent in &parents {
                groups[parent].successors.push(index);
            }
            groups.push(Group {
                operations: block.clone().collect(),
                pair: if guard.is_none() {
                    <[usize; 2]>::try_from(wires[block.start].as_slice()).ok()
                } else {
                    None
                },
                incoming: parents.len(),
                successors: Vec::new(),
            });
        }
        Some(Self {
            graph,
            distance,
            wires,
            groups,
            initial: Vec::new(),
        })
    }

    fn satisfy(&self, node: usize, pending: &mut [usize], mut ready: impl FnMut(usize)) {
        pending[node] = usize::MAX;
        for &child in self.groups[node].successors.iter().rev() {
            pending[child] -= 1;
            if pending[child] == 0 {
                ready(child);
            }
        }
    }

    fn emit(&self, index: usize, layout: &Layout, events: &mut Vec<Event>) {
        let physical = self.wires[index]
            .iter()
            .map(|&wire| layout.physical[wire])
            .collect();
        events.push((Some(index), physical));
    }

    fn emit_group(&self, node: usize, layout: &Layout, events: &mut Vec<Event>) {
        for &index in &self.groups[node].operations {
            self.emit(index, layout, events);
        }
    }

    fn adjacent(&self, node: usize, layout: &Layout) -> bool {
        self.groups[node]
            .pair
            .is_none_or(|[a, b]| self.distance[layout.physical[a]][layout.physical[b]] == 1)
    }

    fn drain_ready<const RECORD: bool>(
        &self,
        layout: &Layout,
        pending: &mut [usize],
        visit: &mut VecDeque<usize>,
        front: &mut Vec<usize>,
        events: &mut Vec<Event>,
        mut following: Option<(&mut Vec<usize>, &mut Vec<usize>)>,
    ) {
        while let Some(node) = visit.pop_front() {
            if self.groups[node].pair.is_some() {
                if let Some((next, reached)) = following.as_mut() {
                    if let Some(index) = next.iter().position(|&other| other == node) {
                        next.swap_remove(index);
                    }
                    reached.push(node);
                }
            }
            if self.adjacent(node, layout) {
                if RECORD {
                    self.emit_group(node, layout, events);
                }
                self.satisfy(node, pending, |child| visit.push_back(child));
            } else {
                front.push(node);
            }
        }
    }

    fn drain_lookahead(
        &self,
        pending: &mut [usize],
        visit: &mut VecDeque<usize>,
        next: &mut Vec<usize>,
    ) {
        while let Some(node) = visit.pop_front() {
            if self.groups[node].pair.is_some() {
                next.push(node);
            } else {
                self.satisfy(node, pending, |child| visit.push_back(child));
            }
        }
    }

    // Qiskit dag.rs, (C) Copyright IBM 2022, Apache-2.0.
    /// Adapted from SabreDAG::only_interactions and reverse_dag. Preserve
    /// every edge (including parallel dependencies) and keep the original
    /// node numbering, so the two sweeps share deterministic tie ordering.
    fn interactions(&self, reverse: bool) -> Self {
        let mut groups: Vec<_> = self
            .groups
            .iter()
            .map(|g| Group {
                pair: g.pair,
                ..Group::default()
            })
            .collect();
        for (parent, group) in self.groups.iter().enumerate() {
            for &child in &group.successors {
                let (from, to) = if reverse {
                    (child, parent)
                } else {
                    (parent, child)
                };
                groups[from].successors.push(to);
                groups[to].incoming += 1;
            }
        }
        Self {
            graph: self.graph,
            wires: self.wires,
            distance: self.distance.clone(),
            groups,
            initial: Vec::new(),
        }
    }

    fn trial(&self, seed: u64) -> Route {
        self.search::<true>(seed, 0.0, &[], 0.).0
    }

    fn search<const RECORD: bool>(
        &self,
        seed: u64,
        home_weight: f64,
        path_rank: &[usize],
        future: f64,
    ) -> (Route, bool) {
        self.search_from::<RECORD>(
            seed,
            home_weight,
            path_rank,
            future,
            Layout::identity(self.graph.len()),
        )
    }

    fn search_from<const RECORD: bool>(
        &self,
        seed: u64,
        home_weight: f64,
        path_rank: &[usize],
        future: f64,
        layout: Layout,
    ) -> (Route, bool) {
        self.search_recording::<RECORD>(seed, home_weight, path_rank, future, layout, None)
    }

    fn search_recording<const RECORD: bool>(
        &self,
        seed: u64,
        home_weight: f64,
        path_rank: &[usize],
        future: f64,
        mut layout: Layout,
        mut draws: Option<&mut Vec<(usize, usize)>>,
    ) -> (Route, bool) {
        let mut had_tie = false;
        let width = self.graph.len();
        let mut rng = Pcg64Mcg::seed_from_u64(seed);

        let mut events = Vec::new();
        let mut swaps = Vec::new();
        if RECORD {
            for &index in &self.initial {
                self.emit(index, &layout, &mut events);
            }
        }
        let mut pending: Vec<_> = self.groups.iter().map(|group| group.incoming).collect();
        let mut visit = pending
            .iter()
            .enumerate()
            .filter_map(|(i, &count)| (count == 0).then_some(i))
            .collect();
        let mut front = Vec::new();
        self.drain_ready::<RECORD>(
            &layout,
            &mut pending,
            &mut visit,
            &mut front,
            &mut events,
            None,
        );
        // No blocked interaction remains. In particular, fully connected
        // targets never need lookahead state or swap scoring buffers.
        if front.is_empty() {
            return ((events, layout, swaps), false);
        }
        // The upstream lookahead frontier has its own predecessor counts.
        // Preserve it as gates advance so a successor is exposed at the same
        // point as in Qiskit's incremental routing state.
        let mut next_pending = pending.clone();
        let mut next = Vec::new();
        let mut reached = Vec::new();
        for &node in &front {
            self.satisfy(node, &mut next_pending, |child| visit.push_back(child));
        }
        self.drain_lookahead(&mut next_pending, &mut visit, &mut next);

        // Use committed SWAP layers as a congestion estimate during
        // strong lookahead. The final replay also scores source gates.
        let track_load = future > 0. && !path_rank.is_empty();
        let mut layers = vec![0usize; if track_load { width } else { 0 }];
        let mut critical = 0usize;
        let mut search_steps = 0;
        let mut front_score = LayerScore::new(width);
        let mut future_score = LayerScore::new(width);
        let mut best = Vec::new();
        let mut decay = vec![1.0_f64; width];
        let mut front_pairs = Vec::new();
        let mut upcoming = Vec::new();
        let mut selected = Vec::new();
        while !front.is_empty() {
            front_pairs.clear();
            front_pairs.extend(front.iter().map(|&node| self.groups[node].pair.unwrap()));
            upcoming.clear();
            upcoming.extend(next.iter().map(|&node| self.groups[node].pair.unwrap()));
            let lookahead_weight = if future == 0. {
                0.5 / width as f64
            } else {
                future
            };
            decay.fill(1.);
            let before = swaps.len();
            front_score.update(&front_pairs, &layout, &self.distance);
            future_score.update(&upcoming, &layout, &self.distance);
            for _ in 0..=10 * width {
                let base = front_score.total + lookahead_weight * future_score.total;
                let mut minimum = f64::INFINITY;
                best.clear();
                for a in front_pairs
                    .iter()
                    .flatten()
                    .map(|&wire| layout.physical[wire])
                {
                    for &b in &self.graph[a] {
                        if b < a && front_score.partner[b].is_some() {
                            continue;
                        }
                        let delta = front_score.delta((a, b), &self.distance)
                            + lookahead_weight * future_score.delta((a, b), &self.distance);
                        let mut score = (base + delta) * decay[a].max(decay[b]);
                        if home_weight != 0. {
                            // Estimate the change in the restoration lower bound.
                            // A SWAP can remove at most two units of travel.
                            let (x, y) = (layout.logical[a], layout.logical[b]);
                            if path_rank.is_empty() {
                                let d = &self.distance;
                                let travel =
                                    (d[a][y] + d[b][x]) as f64 - (d[a][x] + d[b][y]) as f64;
                                score += home_weight * travel * 0.5;
                            } else {
                                // On a line each adjacent exchange adds or
                                // removes exactly one restoration inversion.
                                let ordered =
                                    (path_rank[a] < path_rank[b]) == (path_rank[x] < path_rank[y]);
                                score += if ordered { home_weight } else { -home_weight };
                                if track_load {
                                    let slack = critical - layers[a].max(layers[b]);
                                    score -= 0.005 * slack.min(12) as f64;
                                }
                            }
                        }
                        if score < minimum - 1e-10 {
                            minimum = score;
                            best.clear();
                        }
                        if (score - minimum).abs() <= 1e-10 {
                            best.push((a, b));
                        }
                    }
                }
                had_tie |= best.len() > 1;
                // IndexedRandom::choose draws even on singleton fronts.
                // Preserve every draw so later seeds can replay the full path.
                let index = rng.random_range(..best.len());
                if let Some(trace) = draws.as_mut() {
                    trace.push((best.len(), index));
                }
                let (a, b) = best[index];
                layout.swap((a, b));
                swaps.push((a, b));
                search_steps += 1;
                if search_steps == 5 {
                    decay.fill(1.0);
                    search_steps = 0;
                } else {
                    decay[a] += 0.001;
                    decay[b] += 0.001;
                }
                for physical in [b, a] {
                    if let Some(node) = self.routable_on(physical, &front, &layout) {
                        selected.push(node);
                    }
                }
                if !selected.is_empty() {
                    break;
                }
                front_score.advance((a, b), &front_pairs, &layout, &self.distance);
                future_score.advance((a, b), &upcoming, &layout, &self.distance);
            }
            if selected.is_empty() {
                for swap in swaps.drain(before..).rev() {
                    layout.swap(swap);
                }
                self.force_progress(&front, &mut layout, &mut swaps, &mut selected);
            }
            if track_load {
                for &(a, b) in &swaps[before..] {
                    let d = 1 + layers[a].max(layers[b]);
                    layers[a] = d;
                    layers[b] = d;
                    critical = critical.max(d);
                }
            }
            // Match the upstream DAG rebuild order for inserted SWAP operands.
            if RECORD {
                events.extend(swaps[before..].iter().map(|&(a, b)| (None, vec![b, a])));
            }
            for node in selected.drain(..) {
                let index = front.iter().position(|&other| other == node).unwrap();
                front.swap_remove(index);
                if RECORD {
                    self.emit_group(node, &layout, &mut events);
                }
                self.satisfy(node, &mut pending, |child| visit.push_back(child));
            }
            self.drain_ready::<RECORD>(
                &layout,
                &mut pending,
                &mut visit,
                &mut front,
                &mut events,
                Some((&mut next, &mut reached)),
            );
            for node in reached.drain(..) {
                self.satisfy(node, &mut next_pending, |child| {
                    if pending[node] != usize::MAX {
                        visit.push_back(child);
                    }
                });
            }
            self.drain_lookahead(&mut next_pending, &mut visit, &mut next);
        }
        ((events, layout, swaps), had_tie)
    }

    fn routable_on(&self, physical: usize, front: &[usize], layout: &Layout) -> Option<usize> {
        let logical = layout.logical[physical];
        front.iter().copied().find(|&node| {
            self.groups[node].pair.unwrap().contains(&logical) && self.adjacent(node, layout)
        })
    }

    fn force_progress(
        &self,
        front: &[usize],
        layout: &mut Layout,
        swaps: &mut Vec<Edge>,
        selected: &mut Vec<usize>,
    ) {
        let endpoints = |node: usize| {
            self.groups[node]
                .pair
                .unwrap()
                .map(|wire| layout.physical[wire])
        };
        let node = front
            .iter()
            .copied()
            .min_by_key(|&node| {
                let [a, b] = endpoints(node);
                self.distance[a][b]
            })
            .unwrap();
        let [mut a, b] = endpoints(node);
        let mut path = vec![a];
        while a != b {
            a = *self.graph[a]
                .iter()
                .find(|&&next| self.distance[next][b] < self.distance[a][b])
                .unwrap();
            path.push(a);
        }
        let before = swaps.len();
        let left = (path.len() - 1) / 2;
        swaps.extend((0..left).map(|i| (path[i], path[i + 1])));
        swaps.extend((left + 2..path.len()).rev().map(|i| (path[i], path[i - 1])));
        for &edge in &swaps[before..] {
            layout.swap(edge);
        }
        if let [(a, b)] = swaps[before..] {
            selected.extend(
                [a, b]
                    .into_iter()
                    .filter_map(|q| self.routable_on(q, front, layout)),
            );
        } else {
            selected.push(node);
        }
    }
}

/// Adapted from Qiskit 2.6.2 layout.rs, optimize_initial_layout and
/// layout_trial. (C) Copyright IBM 2022. Apache License, Version 2.0.
/// Modified for connected full-width words. Include a deterministic identity
/// start and bound the trial count because both endpoints must be restored.
pub(super) fn layout_trials(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    seed: u64,
    starts: usize,
) -> Option<Vec<(Layout, Route)>> {
    let problem = Problem::new(graph, wires)?;
    if problem.distance[0].contains(&usize::MAX) {
        return None;
    }
    let forward = problem.interactions(false);
    let backward = problem.interactions(true);
    let mut seeds = Pcg64Mcg::seed_from_u64(seed);
    let mut routes = Vec::new();
    for trial in 0..starts {
        let seed = seeds.next_u64();
        let routing_seed = Pcg64Mcg::seed_from_u64(seed).next_u64();
        let mut layout = Layout::identity(graph.len());
        if trial != 0 {
            layout.physical.shuffle(&mut Pcg64Mcg::seed_from_u64(seed));
            for (q, &slot) in layout.physical.iter().enumerate() {
                layout.logical[slot] = q;
            }
        }
        // A sweep uses the same seed on each iteration. At a fixed
        // point the second sweep would replay exactly the same decisions.
        let start = layout.physical.clone();
        for _ in 0..2 {
            for direction in [&forward, &backward] {
                let ((_, next, _), _) =
                    direction.search_from::<false>(routing_seed, 0., &[], 0., layout);
                layout = next;
            }
            if layout.physical == start {
                break;
            }
        }
        if routes
            .iter()
            .any(|(previous, _): &(Layout, Route)| previous.physical == layout.physical)
        {
            continue;
        }
        let (route, _) = problem.search_from::<true>(routing_seed, 0., &[], 0., layout.clone());
        routes.push((layout, route));
    }
    Some(routes)
}

struct LayerScore {
    disjoint: bool,
    partner: Vec<Option<usize>>,
    total: f64,
}

impl LayerScore {
    fn new(width: usize) -> Self {
        Self {
            disjoint: true,
            partner: vec![None; width],
            total: 0.0,
        }
    }

    fn update(&mut self, pairs: &[[usize; 2]], layout: &Layout, distance: &[Vec<usize>]) {
        self.disjoint = true;
        self.partner.fill(None);
        self.total = 0.0;
        for &[a, b] in pairs {
            let (a, b) = (layout.physical[a], layout.physical[b]);
            self.disjoint &= self.partner[a].is_none() && self.partner[b].is_none();
            self.partner[a] = Some(b);
            self.partner[b] = Some(a);
            self.total += distance[a][b] as f64;
        }
    }

    // Only contributions incident on the exchanged endpoints change.
    // Overlapping lookahead pairs need a full rebuild to preserve ordering.
    fn advance(
        &mut self,
        (a, b): Edge,
        pairs: &[[usize; 2]],
        layout: &Layout,
        distance: &[Vec<usize>],
    ) {
        if !self.disjoint {
            self.update(pairs, layout, distance);
            return;
        }
        if self.partner[a] == Some(b) {
            return;
        }
        self.total += self.delta((a, b), distance);
        self.partner.swap(a, b);
        if let Some(q) = self.partner[a] {
            self.partner[q] = Some(a);
        }
        if let Some(q) = self.partner[b] {
            self.partner[q] = Some(b);
        }
    }

    fn delta(&self, (a, b): Edge, distance: &[Vec<usize>]) -> f64 {
        if self.partner[a] == Some(b) {
            return 0.0;
        }
        let delta = |from: usize, to: usize| {
            self.partner[from].map_or(0.0, |other| {
                distance[to][other] as f64 - distance[from][other] as f64
            })
        };
        delta(a, b) + delta(b, a)
    }
}

// Partition the same seed stream into contiguous chunks. Joining in seed
// order preserves tie-breaking, including equal-cost forward/reverse routes.
pub(super) fn parallel_trials(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    seed: u64,
    trials: usize,
) -> Option<Vec<Route>> {
    let problem = Problem::new(graph, wires)?;
    let seeds: Vec<u64> = Pcg64Mcg::seed_from_u64(seed)
        .sample_iter(rand::distr::StandardUniform)
        .take(trials)
        .collect();
    ordered_trials(&seeds, true, |&seed| {
        let ((_, layout, swaps), _) = problem.search::<false>(seed, 0., &[], 0.);
        (Vec::new(), layout, swaps)
    })
}

// Keep input order even when workers finish in a different order. Small
// trials avoid spawning threads, and failure to spawn falls back locally.
fn ordered_trials<T: Sync>(
    jobs: &[T],
    parallel: bool,
    run: impl Fn(&T) -> Route + Sync,
) -> Option<Vec<Route>> {
    if !parallel || jobs.len() < 2 {
        return Some(jobs.iter().map(run).collect());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(4);
    let solve = |chunk: &[T]| chunk.iter().map(&run).collect::<Vec<_>>();
    std::thread::scope(|scope| {
        let mut chunks = jobs.chunks(jobs.len().div_ceil(workers));
        let first = chunks.next()?;
        let handles: Vec<_> = chunks
            .map(|chunk| {
                (
                    chunk,
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || solve(chunk))
                        .ok(),
                )
            })
            .collect();
        let mut routes = solve(first);
        for (chunk, handle) in handles {
            routes.extend(match handle {
                Some(worker) => worker.join().ok()?,
                None => solve(chunk),
            });
        }
        Some(routes)
    })
}

pub(super) fn balanced_trials(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    path: Option<&[usize]>,
) -> Option<Vec<Route>> {
    let problem = Problem::new(graph, wires)?;
    let mut rank = Vec::new();
    if let Some(path) = path {
        rank.resize(path.len(), 0);
        for (i, &q) in path.iter().enumerate() {
            rank[q] = i;
        }
    }
    // First vary the price of restoring the layout at normal lookahead.
    // Then explore stronger lookahead for longer chains of interactions.
    let policies = [
        (0.04, 0.),
        (0.18, 0.),
        (0.002, 0.),
        (0.01, 0.),
        (0.02, 0.15),
        (0.08, 0.35),
        (0.15, 0.45),
        (0.01, 0.25),
    ];
    let jobs: Vec<_> = policies.into_iter().enumerate().collect();
    ordered_trials(
        &jobs,
        graph.len() >= 32 && wires.len() >= 64,
        |&(i, (weight, future))| {
            let ((_, layout, swaps), _) = problem.search::<false>(i as u64, weight, &rank, future);
            (Vec::new(), layout, swaps)
        },
    )
}

// Find the earliest different tie decision without building several DAGs.
// Replay singleton draws too, matching search_recording's RNG consumption.
pub(super) fn divergent_seed(seed: u64, draws: &[(usize, usize)]) -> Option<u64> {
    if !draws.iter().any(|&(n, _)| n > 1) {
        return None;
    }
    (1..=8)
        .filter_map(|offset| {
            let next = seed.wrapping_add(offset);
            let mut rng = Pcg64Mcg::seed_from_u64(next);
            draws
                .iter()
                .position(|&(n, i)| rng.random_range(..n) != i)
                .map(|index| (index, offset, next))
        })
        .min()
        .map(|(_, _, next)| next)
}

// An owned snapshot of one forward DAG. Reuse it only to change the
// random choices on the very same validated word, never on its reduction.
#[derive(Default)]
pub(super) struct Replay {
    pub(super) draws: Vec<(usize, usize)>,
    groups: Vec<Group>,
    initial: Vec<usize>,
    pub(super) wires: Vec<Vec<usize>>,
}

impl Replay {
    pub(super) fn route(
        self,
        graph: &[Vec<usize>],
        distance: super::static_pipeline::Distances,
        seed: u64,
    ) -> Route {
        let problem = Problem {
            graph,
            distance,
            wires: &self.wires,
            groups: self.groups,
            initial: self.initial,
        };
        problem.search::<true>(seed, 0.04, &[], 0.).0
    }
}

// The restored device path needs the physical events as well as the
// final swap count. Score the return to identity during SABRE search.
pub(super) fn restored_trials(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    distance: super::static_pipeline::Distances,
    path: Option<&[usize]>,
    seed: u64,
    mut replay: Option<&mut Replay>,
) -> Option<(Route, Option<Route>)> {
    let problem = Problem::with_distances(graph, wires, distance)?;
    let mut rank = Vec::new();
    if let Some(line) = path {
        rank.resize(line.len(), 0);
        for (i, &q) in line.iter().enumerate() {
            rank[q] = i;
        }
    }
    let first = problem
        .search_recording::<true>(
            seed,
            0.04,
            &rank,
            0.,
            Layout::identity(graph.len()),
            replay.as_deref_mut().map(|p| &mut p.draws),
        )
        .0;
    let other = problem.search::<true>(seed, 0.15, &rank, 0.45).0;
    let second = (other.0 != first.0).then_some(other);
    if let Some(saved) = replay {
        if second.is_none() {
            saved.groups = problem.groups;
            saved.initial = problem.initial;
        } else {
            saved.draws.clear();
        }
    }
    Some((first, second))
}

/// Closed routing consumes unique candidates, not a fixed number of trials.
/// A tie is the only point where a different seed can change the route.
pub(super) fn closed_trials<'a>(
    graph: &'a [Vec<usize>],
    wires: &'a [Vec<usize>],
    distance: super::static_pipeline::Distances,
    seed: u64,
    trials: usize,
) -> Option<impl Iterator<Item = Route> + 'a> {
    let problem = Problem::with_distances(graph, wires, distance)?;
    let mut seeds = Pcg64Mcg::seed_from_u64(seed)
        .sample_iter(rand::distr::StandardUniform)
        .take(trials);
    // Only collapse trials within this exact DAG. Equal draws imply
    // identical frontiers, swaps and emitted group order by induction.
    // Bound replay work for callers requesting unusually large budgets.
    let mut traces: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut explore = true;
    Some(std::iter::from_fn(move || {
        if !explore {
            return None;
        }
        let track = (2..=20).contains(&trials) && wires.len() <= 256 && graph.len() <= 16;
        for seed in seeds.by_ref() {
            if track
                && traces.iter().any(|trace| {
                    let mut rng = Pcg64Mcg::seed_from_u64(seed);
                    trace
                        .iter()
                        .all(|&(len, index)| rng.random_range(..len) == index)
                })
            {
                continue;
            }
            let mut draws = Vec::new();
            let (route, had_tie) = problem.search_recording::<true>(
                seed,
                0.,
                &[],
                0.,
                Layout::identity(graph.len()),
                track.then_some(&mut draws),
            );
            explore = had_tie;
            if track && had_tie {
                traces.push(draws);
            }
            return Some(route);
        }
        None
    }))
}

pub(super) fn trial_routes<'a, const RECORD: bool>(
    graph: &'a [Vec<usize>],
    wires: &'a [Vec<usize>],
    seed: u64,
    trials: usize,
) -> Option<impl Iterator<Item = Route> + 'a> {
    let problem = Problem::new(graph, wires)?;
    Some(
        Pcg64Mcg::seed_from_u64(seed)
            .sample_iter(rand::distr::StandardUniform)
            .take(trials)
            .map(move |seed| problem.search::<RECORD>(seed, 0., &[], 0.).0),
    )
}

pub(super) fn route(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    seed: u64,
    trials: usize,
) -> Option<Route> {
    let mut best: Option<Route> = None;
    for candidate in trial_routes::<true>(graph, wires, seed, trials)? {
        if candidate.2.is_empty() {
            return Some(candidate);
        }
        if best
            .as_ref()
            .is_none_or(|route| candidate.2.len() < route.2.len())
        {
            best = Some(candidate);
        }
    }
    best
}

/// Route static logical operands without examining or rewriting gate matrices.
#[pyfunction]
pub(super) fn route_static_sabre(
    py: Python<'_>,
    neighbors: Vec<Vec<usize>>,
    wires: Vec<Vec<usize>>,
    seed: u64,
    trials: usize,
) -> PyResult<(Vec<Event>, Vec<usize>)> {
    if !valid_route_input(&neighbors, &wires, trials) {
        return Err(PyValueError::new_err("invalid static SABRE input"));
    }
    py.detach(move || {
        route(&neighbors, &wires, seed, trials)
            .map(|(events, layout, _)| (events, layout.physical))
            .ok_or_else(|| {
                PyValueError::new_err("static SABRE interaction spans disconnected components")
            })
    })
}

fn valid_route_input(neighbors: &[Vec<usize>], wires: &[Vec<usize>], trials: usize) -> bool {
    let width = neighbors.len();
    width > 0
        && trials > 0
        && neighbors.iter().enumerate().all(|(a, row)| {
            row.iter().enumerate().all(|(i, &b)| {
                a != b && b < width && neighbors[b].contains(&a) && !row[..i].contains(&b)
            })
        })
        && wires.iter().all(|qubits| {
            (1..=2).contains(&qubits.len())
                && qubits.iter().all(|&q| q < width)
                && !matches!(qubits.as_slice(), [a, b] if a == b)
        })
}

type BranchStep = (usize, u8, Vec<usize>);
type Branch = (usize, usize, Vec<BranchStep>);
type DynamicRoute = (Vec<Event>, Vec<usize>, Vec<Branch>);

/// Route a single guarded operation from the outer layout. Undoing this path
/// under the same guard gives both outcomes the same layout at the join.
fn branch_swaps(problem: &Problem<'_>, mut placed: [usize; 2]) -> (Vec<Edge>, [usize; 2]) {
    let mut swaps = Vec::new();
    while problem.distance[placed[0]][placed[1]] > 1 {
        // Move both ends toward the meeting edge. The two disjoint swap
        // chains can execute concurrently under the same classical guard.
        let side = swaps.len() % 2;
        let from = placed[side];
        let to = placed[1 - side];
        let next = problem.graph[from]
            .iter()
            .copied()
            .find(|&neighbor| problem.distance[neighbor][to] < problem.distance[from][to])
            .expect("a guarded interaction is in a connected component");
        swaps.push((from, next));
        placed[side] = next;
    }
    (swaps, placed)
}

fn separately_routed_steps(problem: &Problem<'_>, events: &[Event]) -> Vec<BranchStep> {
    let mut steps = Vec::new();
    for (source, physical) in events {
        let source = source.expect("a guarded block contains only source operations");
        if let &[first, second] = physical.as_slice() {
            let (swaps, placement) = branch_swaps(problem, [first, second]);
            steps.extend(swaps.iter().map(|&(a, b)| (source, 1, vec![a, b])));
            steps.push((source, 0, placement.to_vec()));
            steps.extend(
                swaps
                    .into_iter()
                    .rev()
                    .map(|(a, b)| (source, 2, vec![a, b])),
            );
        } else {
            steps.push((source, 0, physical.clone()));
        }
    }
    steps
}

fn branch_cost(width: usize, steps: &[BranchStep]) -> (usize, usize) {
    let mut layers = vec![0; width];
    let mut swaps = 0;
    for (_, phase, physical) in steps {
        let layer = 1 + physical.iter().map(|&wire| layers[wire]).max().unwrap_or(0);
        for &wire in physical {
            layers[wire] = layer;
        }
        swaps += usize::from(*phase != 0);
    }
    (swaps, layers.into_iter().max().unwrap_or(0))
}

fn route_guarded_block(problem: &Problem<'_>, events: &[Event], seed: u64) -> Vec<BranchStep> {
    let mut best = separately_routed_steps(problem, events);
    if events.len() == 1 || best.len() == events.len() {
        return best;
    }

    // Operations in this subproblem start on their mapped entry wires. The
    // branch layout uses entry positions as token names, so restoring identity
    // here restores precisely the outer layout at the branch join.
    let entry: Vec<_> = events
        .iter()
        .map(|(_, physical)| physical.clone())
        .collect();
    let Some(inner) = Problem::with_distances(problem.graph, &entry, problem.distance.clone())
    else {
        return best;
    };
    let (inner_events, layout, swaps) = inner.trial(seed);
    let mut steps = Vec::new();
    let mut pending = Vec::new();
    for (position, physical) in inner_events {
        if let Some(position) = position {
            let source = events[position].0.expect("branch source operation");
            steps.extend(pending.drain(..).map(|wires| (source, 1, wires)));
            steps.push((source, 0, physical));
        } else {
            pending.push(physical);
        }
    }
    let anchor = events[0].0.expect("branch anchor");
    steps.extend(
        restore_route(&layout, problem.graph, &swaps)
            .into_iter()
            .map(|(a, b)| (anchor, 2, vec![a, b])),
    );
    let width = problem.graph.len();
    if branch_cost(width, &steps) < branch_cost(width, &best) {
        best = steps;
    }
    best
}

#[pyfunction]
pub(super) fn route_dynamic_sabre(
    py: Python<'_>,
    neighbors: Vec<Vec<usize>>,
    wires: Vec<Vec<usize>>,
    accesses: Vec<ClassicalAccess>,
    seed: u64,
    trials: usize,
) -> PyResult<DynamicRoute> {
    if !valid_route_input(&neighbors, &wires, trials)
        || accesses.len() != wires.len()
        || accesses
            .iter()
            .zip(&wires)
            .any(|(&(write, guard), operands)| {
                write.is_some() && (guard.is_some() || operands.len() != 1)
            })
    {
        return Err(PyValueError::new_err("invalid dynamic SABRE input"));
    }
    py.detach(move || {
        let blocks = dynamic_blocks(&accesses);
        let mut guarded_lengths = vec![0; wires.len()];
        for block in &blocks {
            if accesses[block.start].1.is_some() {
                guarded_lengths[block.start] = block.len();
            }
        }
        let problem = Problem::with_classical_order(&neighbors, &wires, &accesses, &blocks)
            .ok_or_else(|| {
                PyValueError::new_err("dynamic SABRE interaction or guard is unresolved")
            })?;
        let mut best = None;
        let mut best_cost = usize::MAX;
        let seeds = Pcg64Mcg::seed_from_u64(seed)
            .sample_iter(rand::distr::StandardUniform)
            .take(trials);
        for seed in seeds {
            let (events, layout, global_swaps) = problem.trial(seed);
            let branches: Vec<_> = events
                .iter()
                .enumerate()
                .filter_map(|(position, (source, _))| {
                    let source = (*source)?;
                    let length = guarded_lengths[source];
                    if length == 0 {
                        return None;
                    }
                    let steps =
                        route_guarded_block(&problem, &events[position..position + length], seed);
                    (length > 1 || steps.len() > 1).then_some((source, length, steps))
                })
                .collect();
            let cost = 2 * global_swaps.len()
                + branches
                    .iter()
                    .map(|(_, length, steps)| steps.len() - length)
                    .sum::<usize>();
            if cost < best_cost {
                best_cost = cost;
                best = Some((events, layout.physical, branches));
            }
            if global_swaps.is_empty() {
                break;
            }
        }
        best.ok_or_else(|| PyValueError::new_err("dynamic SABRE found no trial"))
    })
}

// Mirror the small, static trajectory of topology/sabre.py. The winner of a
// seeded trial is scored, but never steers the following reverse sweep.
type ManualTrial = (
    usize,
    Vec<usize>,
    Vec<Vec<usize>>,
    Vec<Edge>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
    Vec<usize>,
);

struct ManualProblem<'a> {
    graph: &'a [Vec<usize>],
    distance: &'a [Vec<usize>],
    ops: &'a [Vec<usize>],
    successors: Vec<Vec<usize>>,
    pending: Vec<usize>,
}

impl<'a> ManualProblem<'a> {
    fn new(graph: &'a [Vec<usize>], distance: &'a [Vec<usize>], ops: &'a [Vec<usize>]) -> Self {
        let mut successors = vec![Vec::new(); ops.len()];
        let mut pending = vec![0; ops.len()];
        let mut last: Vec<Option<usize>> = vec![None; graph.len()];
        for (i, wires) in ops.iter().enumerate() {
            for &q in wires {
                if let Some(prev) = last[q].replace(i) {
                    successors[prev].push(i);
                    pending[i] += 1;
                }
            }
        }
        Self {
            graph,
            distance,
            ops,
            successors,
            pending,
        }
    }

    fn trial(&self, initial: &Layout, mut random: Option<&[u8]>) -> Option<(Layout, ManualTrial)> {
        let mut layout = initial.clone();
        let mut pending = self.pending.clone();
        let mut front: Vec<_> = (0..pending.len()).filter(|&i| pending[i] == 0).collect();
        let mut sequence = Vec::new();
        let mut placements = vec![Vec::new(); self.ops.len()];
        let (mut swaps, mut offsets, mut anchors) = (Vec::new(), Vec::new(), Vec::new());
        let mut stalled = Vec::new();
        while !front.is_empty() {
            let start = sequence.len();
            let mut following = Vec::new();
            front.retain(|&i| {
                let w = &self.ops[i];
                if w.len() == 2 && self.distance[layout.physical[w[0]]][layout.physical[w[1]]] != 1
                {
                    return true;
                }
                sequence.push(i);
                placements[i] = w.iter().map(|&q| layout.physical[q]).collect();
                for &j in &self.successors[i] {
                    pending[j] -= 1;
                    if pending[j] == 0 {
                        following.push(j);
                    }
                }
                false
            });
            if sequence.len() != start {
                front.extend(following);
                stalled.clear();
                continue;
            }
            // Delegate the entire trajectory on a cycle. The Python planner
            // owns shortest-path rollback and its source anchor policy.
            if stalled.len() >= 4 * self.graph.len() || stalled.contains(&layout.physical) {
                return None;
            }
            stalled.push(layout.physical.clone());
            let mut queue = VecDeque::from(front.clone());
            let mut seen = vec![false; self.ops.len()];
            for &i in &front {
                seen[i] = true;
            }
            let mut extra = Vec::new();
            let mut skip = front.len();
            while let Some(i) = queue.pop_front() {
                if skip > 0 {
                    skip -= 1;
                } else if self.ops[i].len() == 2 {
                    extra.push(i);
                    if extra.len() == 20 {
                        break;
                    }
                }
                for &j in &self.successors[i] {
                    if !std::mem::replace(&mut seen[j], true) {
                        queue.push_back(j);
                    }
                }
            }
            let mut choices = Vec::new();
            for &i in &front {
                for &wire in &self.ops[i] {
                    let a = layout.physical[wire];
                    for &b in &self.graph[a] {
                        choices.push((a.min(b), a.max(b)));
                    }
                }
            }
            choices.sort_unstable();
            choices.dedup();
            if let Some(ref mut bytes) = random {
                // Random.shuffle draws the high bit_length(n) bits from a
                // fresh word per attempt, rejecting draws outside [0, n).
                for n in (2..=choices.len()).rev() {
                    let bits = usize::BITS - n.leading_zeros();
                    loop {
                        let (&v, rest) = bytes.split_first()?;
                        *bytes = rest;
                        let j = (v >> (8 - bits)) as usize;
                        if j < n {
                            choices.swap(n - 1, j);
                            break;
                        }
                    }
                }
            }
            let mut best = None;
            let mut minimum = f64::INFINITY;
            for edge in choices {
                layout.swap(edge);
                let separation = |i: usize| {
                    let w = &self.ops[i];
                    self.distance[layout.physical[w[0]]][layout.physical[w[1]]] as f64
                };
                let mut score =
                    front.iter().map(|&i| separation(i)).sum::<f64>() / front.len() as f64;
                if !extra.is_empty() {
                    let (mut sum, mut weight) = (0., 1.);
                    for &i in &extra {
                        sum += weight * separation(i);
                        weight *= 0.9;
                    }
                    score += 0.5 * sum / extra.len() as f64;
                }
                layout.swap(edge);
                if score < minimum {
                    minimum = score;
                    best = Some(edge);
                }
            }
            let edge = best?;
            layout.swap(edge);
            swaps.push(edge);
            offsets.push(sequence.len());
            anchors.push(front[0]);
        }
        let restore =
            |at: &Layout| super::static_pipeline::restore(&mut at.clone(), self.graph).len();
        let cost = swaps.len() + restore(&layout).min(swaps.len() + restore(initial));
        let result = (
            cost,
            sequence,
            placements,
            swaps,
            offsets,
            anchors,
            initial.physical.clone(),
            layout.physical.clone(),
        );
        Some((layout, result))
    }
}

#[pyfunction]
pub(super) fn manual_layout_trials(
    py: Python<'_>,
    width: usize,
    edges: Vec<Edge>,
    ops: Vec<Vec<usize>>,
    streams: Vec<Vec<u8>>,
    rounds: usize,
) -> PyResult<Option<Vec<ManualTrial>>> {
    if !(2..=10).contains(&width) || ops.len() > 64 || rounds > 5 || streams.len() != 3 {
        return Ok(None);
    }
    let graph = super::static_pipeline::checked_graph(width, edges)?;
    if !valid_route_input(&graph, &ops, 1) {
        return Err(PyValueError::new_err("invalid manual layout operands"));
    }
    Ok(py.detach(move || {
        let distance = distances(&graph);
        if distance[0].contains(&usize::MAX) {
            return None;
        }
        let reversed: Vec<_> = ops.iter().rev().cloned().collect();
        let forward = ManualProblem::new(&graph, &distance, &ops);
        let backward = ManualProblem::new(&graph, &distance, &reversed);
        let mut initial = Layout::identity(width);
        let mut previous = usize::MAX;
        let mut candidates = Vec::new();
        for round in 0..=rounds {
            let (endpoint, mut best) = forward.trial(&initial, None)?;
            let cost = best.0;
            if !best.3.is_empty() {
                for stream in &streams {
                    let (_, alternative) = forward.trial(&initial, Some(stream))?;
                    if alternative.0 < best.0 {
                        best = alternative;
                    }
                }
            }
            candidates.push(best);
            if round == rounds || cost >= previous || cost == 0 {
                break;
            }
            let (next, _) = backward.trial(&endpoint, None)?;
            if next.physical == initial.physical {
                break;
            }
            initial = next;
            previous = cost;
        }
        Some(candidates)
    }))
}

// Traverse from the fixed endpoint. Keep a small set of alternative
// placements per exchange count, including their physical layer clocks.
#[derive(Clone, Copy, Default)]
struct Placement {
    slots: [u8; 10],
    owners: [u8; 10],
    displacement: usize,
    layers: [u8; 10],
    delayed: [u8; 10],
    pending: [u8; 10],
    history: [u8; 32],
    done: u64,
}

impl Placement {
    fn tick(&mut self, a: usize, b: usize) {
        let layer = self.layers[a].max(self.layers[b]) + 1;
        self.layers[a] = layer;
        self.layers[b] = layer;
    }

    // Deliver queued single-wire gates to idle slots before a SWAP.
    // Pending gates that did not fit follow the logical state across it.
    fn exchange(&mut self, a: usize, b: usize) {
        self.tick(a, b);
        let layer = self.delayed[a].max(self.delayed[b]);
        for slot in [a, b] {
            self.pending[slot] = self.pending[slot].saturating_sub(layer - self.delayed[slot]);
            self.delayed[slot] = layer + 1;
        }
        self.pending.swap(a, b);
    }

    fn height(&self) -> usize {
        let delayed = (0..10)
            .map(|q| self.delayed[q] + self.pending[q])
            .max()
            .unwrap();
        delayed.min(*self.layers.iter().max().unwrap()) as usize
    }

    fn advance(&mut self, ops: &[(usize, usize, u64)], distance: &[Vec<usize>]) -> usize {
        let mut gap = 0;
        let mut pending = ((1u64 << ops.len()) - 1) & !self.done;
        while pending != 0 {
            let i = pending.trailing_zeros() as usize;
            let bit = 1u64 << i;
            pending &= pending - 1;
            let (x, y, prior) = ops[i];
            let (a, b) = (self.slots[x] as usize, self.slots[y] as usize);
            let hops = distance[a][b];
            if prior & !self.done == 0 && hops <= 1 {
                self.tick(a, b);
                if x == y {
                    self.pending[a] += 1;
                } else {
                    let layer = (self.delayed[a] + self.pending[a])
                        .max(self.delayed[b] + self.pending[b])
                        + 1;
                    self.delayed[a] = layer;
                    self.delayed[b] = layer;
                    self.pending[a] = 0;
                    self.pending[b] = 0;
                }
                self.done |= bit;
            } else {
                gap += hops.saturating_sub(1) * if prior & !self.done == 0 { 4 } else { 1 };
            }
        }
        gap
    }
}

#[pyfunction]
pub(super) fn manual_frontier(
    py: Python<'_>,
    width: usize,
    edges: Vec<Edge>,
    ops: Vec<Vec<usize>>,
    fixed: bool,
    limit: usize,
    depth: usize,
) -> PyResult<Option<(Vec<Edge>, Option<super::static_pipeline::Timing>)>> {
    if !(2..=10).contains(&width) || !(2..=32).contains(&ops.len()) || !(2..=32).contains(&limit) {
        return Ok(None);
    }
    let graph = super::static_pipeline::checked_graph(width, edges)?;
    if !valid_route_input(&graph, &ops, 1) {
        return Err(PyValueError::new_err("invalid manual frontier operands"));
    }
    Ok(py.detach(move || {
        let distance = distances(&graph);
        if distance[0].contains(&usize::MAX) {
            return None;
        }
        let mut edges = Vec::new();
        for (a, row) in graph.iter().enumerate() {
            edges.extend(row.iter().filter(|&&b| a < b).map(|&b| (a, b)));
        }
        let mut prior = [0u64; 10];
        let mut gates = Vec::new();
        for (i, w) in ops.iter().enumerate() {
            let (x, y) = (w[0], w[w.len() - 1]);
            gates.push((x, y, prior[x] | prior[y]));
            prior[x] = 1 << i;
            prior[y] = 1 << i;
        }
        let identity = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut root = Placement {
            slots: identity,
            owners: identity,
            ..Placement::default()
        };
        root.advance(&gates, &distance);
        let mut frontier = vec![root];
        let capacity = if width > 6 {
            48
        } else if limit > 12 {
            32
        } else {
            24
        };
        let mut next = Vec::with_capacity(capacity * edges.len());
        let mut order = Vec::with_capacity(capacity * edges.len());
        // Once all gates have run, undoing the outward walk is a legal
        // restoration even if its intermediate states fall out of the beam.
        // Keep the shortest such walk as an upper bound, but continue
        // searching for a cheaper or shallower restoration.
        let mut mirrored = None;
        let mut mirror_length = limit + 1;
        let mut mirror_depth = usize::MAX;
        for step in 1..=limit {
            let mut winner = None;
            let mut best = depth.saturating_add(usize::from(step < limit));
            next.clear();
            order.clear();
            for node in &frontier {
                for (index, &(a, b)) in edges.iter().enumerate() {
                    let x = node.owners[a] as usize;
                    let y = node.owners[b] as usize;
                    // Only the exchanged logical wires change their distance
                    // to home. Prune before replaying the outstanding gates.
                    let displacement = if fixed {
                        node.displacement - distance[x][a] - distance[y][b]
                            + distance[x][b]
                            + distance[y][a]
                    } else {
                        0
                    };
                    let home = displacement.div_ceil(2);
                    if home + step > limit {
                        continue;
                    }
                    let mut child = *node;
                    child.displacement = displacement;
                    child.history[step - 1] = index as u8;
                    child.exchange(a, b);
                    child.slots.swap(x, y);
                    child.owners.swap(a, b);
                    let gap = child.advance(&gates, &distance);
                    let height = child.height();
                    if height > depth {
                        continue;
                    }
                    let remaining = gates.len() - child.done.count_ones() as usize;
                    if remaining == 0 && (!fixed || child.slots == identity) {
                        if height < best {
                            best = height;
                            winner = Some(child);
                        }
                        continue;
                    }
                    if remaining == 0 && step * 2 <= limit && step * 2 <= mirror_length {
                        let mut closed = child;
                        for j in 0..step {
                            let edge = child.history[step - 1 - j];
                            closed.history[step + j] = edge;
                            let (left, right) = edges[edge as usize];
                            closed.exchange(left, right);
                        }
                        let height = closed.height();
                        if height <= depth && (step * 2, height) < (mirror_length, mirror_depth) {
                            mirror_length = step * 2;
                            mirror_depth = height;
                            mirrored = Some(closed.history);
                        }
                    }
                    if step == limit {
                        continue;
                    }
                    let weight = if width <= 6 && limit > 12 { 1 } else { 3 };
                    let rank = 4 * remaining + gap + weight * height + home;
                    // At most 48 * 45 children. Include the insertion
                    // index so ties retain the original traversal order.
                    order.push(((rank as u32) << 16) | next.len() as u32);
                    next.push(child);
                }
            }
            let mut history = winner.map(|node| node.history);
            if step == mirror_length && mirror_depth < best {
                history = mirrored;
            }
            if let Some(history) = history {
                let path: Vec<_> = history[..step].iter().map(|&i| edges[i as usize]).collect();
                let timing = super::static_pipeline::retime_manual_route(&graph, &ops, &path);
                return Some((path, timing));
            }
            order.sort_unstable();
            frontier.clear();
            for &key in &order {
                let candidate = next[(key & 0xffff) as usize];
                if frontier
                    .iter()
                    .any(|p| p.slots == candidate.slots && p.done == candidate.done)
                {
                    continue;
                }
                frontier.push(candidate);
                if frontier.len() == capacity {
                    break;
                }
            }
            if frontier.is_empty() && mirrored.is_none() {
                break;
            }
        }
        None
    }))
}

#[cfg(test)]
mod parallel_tests {
    use super::*;

    #[test]
    fn saved_forward_dag_matches_a_fresh_trial() {
        let graph = vec![vec![1, 3], vec![0, 2], vec![1, 3], vec![0, 2]];
        let wires = vec![vec![0, 2], vec![3, 0], vec![0, 1]];
        let distance = distances(&graph);
        let mut replay = Replay::default();
        let (_, second) = restored_trials(
            &graph,
            &wires,
            distance.clone(),
            None,
            19,
            Some(&mut replay),
        )
        .unwrap();
        assert!(second.is_none());
        let next = divergent_seed(19, &replay.draws).unwrap();
        replay.wires = wires.clone();
        let saved = replay.route(&graph, distance.clone(), next);
        let fresh = Problem::with_distances(&graph, &wires, distance)
            .unwrap()
            .search::<true>(next, 0.04, &[], 0.)
            .0;
        assert_eq!(saved.0, fresh.0);
        assert_eq!(saved.1.physical, fresh.1.physical);
        assert_eq!(saved.2, fresh.2);
    }

    #[test]
    fn divergent_seed_preserves_singleton_draws_and_wraps() {
        assert_eq!(divergent_seed(7, &[]), None);
        assert_eq!(divergent_seed(7, &[(1, 0), (1, 0)]), None);
        for seed in [0, 19, u64::MAX] {
            let sample = |seed| {
                let mut rng = Pcg64Mcg::seed_from_u64(seed);
                [1usize, 1, 3, 2, 1, 5].map(|n| (n, rng.random_range(..n)))
            };
            let draws = sample(seed);
            let expected = (1..=8)
                .filter_map(|offset| {
                    let other = sample(seed.wrapping_add(offset));
                    draws
                        .iter()
                        .zip(other.iter())
                        .position(|(a, b)| a != b)
                        .map(|j| (j, offset))
                })
                .min()
                .unwrap();
            assert_eq!(
                divergent_seed(seed, &draws),
                Some(seed.wrapping_add(expected.1))
            );
        }
    }

    #[test]
    fn compact_order_matches_heap_and_general_dag() {
        let mut rng = Pcg64Mcg::seed_from_u64(2026121655);
        for width in [1usize, 2, 3, 4, 8, 16, 32, 63, 64, 65] {
            let graph: Vec<Vec<_>> = (0..width)
                .map(|a| (0..width).filter(|&b| b != a).collect())
                .collect();
            let d = distances(&graph);
            for n in 0..160 {
                let wires: Vec<Vec<usize>> = (0..n)
                    .map(|_| {
                        let a = rng.random_range(0..width);
                        let b = rng.random_range(0..width);
                        if a == b || rng.random_bool(0.4) {
                            vec![a]
                        } else {
                            vec![a, b]
                        }
                    })
                    .collect();
                assert_eq!(topological_order(width, &wires), heap_order(width, &wires));
                let p = Problem::with_distances(&graph, &wires, d.clone()).unwrap();
                let mut pending: Vec<_> = p.groups.iter().map(|g| g.incoming).collect();
                let mut queue: VecDeque<_> =
                    (0..pending.len()).filter(|&i| pending[i] == 0).collect();
                let mut expected = p.initial.clone();
                while let Some(i) = queue.pop_front() {
                    expected.extend_from_slice(&p.groups[i].operations);
                    p.satisfy(i, &mut pending, |j| queue.push_back(j));
                }
                assert_eq!(adjacent_order(width, &wires), expected);
            }
        }
    }

    #[test]
    fn adjacent_schedule_keeps_first_trial_order() {
        let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let ops = vec![
            vec![3],
            vec![1],
            vec![2, 3],
            vec![1, 0],
            vec![1],
            vec![3, 2],
            vec![2, 1],
            vec![0],
            vec![3],
            vec![1, 0],
        ];
        for end in 0..=ops.len() {
            let wires = &ops[..end];
            let order = adjacent_order(graph.len(), wires);
            let (events, _, swaps) = closed_trials(&graph, wires, distances(&graph), 31, 8)
                .unwrap()
                .next()
                .unwrap();
            assert!(swaps.is_empty());
            assert_eq!(order.len(), end);
            for (index, (event, placed)) in order.into_iter().zip(events) {
                assert_eq!(event, Some(index));
                assert_eq!(placed, wires[index]);
            }
        }
    }

    #[test]
    fn closed_trials_preserve_the_first_occurrence_of_each_route() {
        let graph = vec![vec![1], vec![0, 2], vec![1]];
        for ops in [
            vec![vec![0, 2], vec![0, 1]],
            vec![vec![0, 2]],
            vec![vec![0, 2], vec![1], vec![1, 2], vec![0, 1], vec![2, 0]],
        ] {
            for seed in 0..32 {
                let unique = |routes: Vec<Route>| {
                    let mut distinct = Vec::new();
                    for (events, layout, swaps) in routes {
                        let key = (events, layout.physical, swaps);
                        if !distinct.contains(&key) {
                            distinct.push(key);
                        }
                    }
                    distinct
                };
                let fast: Vec<_> = closed_trials(&graph, &ops, distances(&graph), seed, 8)
                    .unwrap()
                    .collect();
                if ops.len() == 1 {
                    assert!(fast.len() <= 2);
                }
                assert_eq!(
                    unique(fast),
                    unique(
                        trial_routes::<true>(&graph, &ops, seed, 8)
                            .unwrap()
                            .collect()
                    )
                );
            }
        }
    }

    #[test]
    fn balanced_path_trials_replay_in_stable_order() {
        let path: Vec<usize> = (0..32).collect();
        let graph: Vec<Vec<_>> = path
            .iter()
            .map(|&i| {
                path.iter()
                    .copied()
                    .filter(|&j| i.abs_diff(j) == 1)
                    .collect()
            })
            .collect();
        let ops: Vec<_> = (0..64).map(|i| vec![i % 32, (i * 3 + 7) % 32]).collect();
        let batch = || balanced_trials(&graph, &ops, Some(&path)).unwrap();
        let routes = batch();
        assert_eq!(routes.len(), 8);
        for ((_, layout, swaps), (_, _, expected)) in routes.into_iter().zip(batch()) {
            assert_eq!(swaps, expected);
            let mut replay = Layout::identity(32);
            for (a, b) in swaps {
                assert!(graph[a].contains(&b));
                replay.swap((a, b));
            }
            assert_eq!(layout.physical, replay.physical);
        }
    }

    #[test]
    fn incremental_scores_match_rebuilds_after_every_exchange() {
        let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2, 4], vec![3]];
        let distance = distances(&graph);
        for pairs in [[[0, 3], [1, 2]], [[0, 3], [1, 3]]] {
            let mut layout = Layout::identity(5);
            let mut score = LayerScore::new(5);
            score.update(&pairs, &layout, &distance);
            for edge in [(0, 1), (2, 3), (3, 4), (1, 2), (0, 1), (2, 3)] {
                layout.swap(edge);
                score.advance(edge, &pairs, &layout, &distance);
                let mut rebuilt = LayerScore::new(5);
                rebuilt.update(&pairs, &layout, &distance);
                assert_eq!(score.partner, rebuilt.partner);
                assert_eq!(score.total, rebuilt.total);
            }
        }
    }

    #[test]
    fn closed_trials_follow_serial_seed_order() {
        let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let ops = vec![vec![0, 3], vec![1, 2], vec![3, 1], vec![0, 2]];
        let batch = parallel_trials(&graph, &ops, 19, 20).unwrap();
        let serial = trial_routes::<true>(&graph, &ops, 19, 20).unwrap();
        assert_eq!(batch.len(), 20);
        for ((_, layout, swaps), (_, reference, expected)) in batch.into_iter().zip(serial) {
            assert_eq!(layout.physical, reference.physical);
            assert_eq!(swaps, expected);
        }
    }

    #[test]
    fn layout_sweeps_replay_the_complete_dag() {
        let graph = vec![vec![1], vec![0, 2], vec![1, 3], vec![2]];
        let wires = vec![
            vec![1],
            vec![0, 3],
            vec![3],
            vec![2, 1],
            vec![0, 2],
            vec![3, 1],
            vec![1, 2],
        ];
        let trials = layout_trials(&graph, &wires, 19, 3).unwrap();
        assert!(trials
            .iter()
            .any(|(start, _)| start.physical != [0, 1, 2, 3]));
        for (mut start, (events, end, _)) in trials {
            let mut seen = vec![false; wires.len()];
            for (index, slots) in events {
                if slots.len() == 2 {
                    assert!(graph[slots[0]].contains(&slots[1]));
                }
                if let Some(i) = index {
                    assert!(!seen[i]);
                    for &q in &wires[i] {
                        assert!((0..i).all(|j| seen[j] || !wires[j].contains(&q)));
                    }
                    assert_eq!(
                        slots,
                        wires[i]
                            .iter()
                            .map(|&q| start.physical[q])
                            .collect::<Vec<_>>()
                    );
                    seen[i] = true;
                } else {
                    start.swap((slots[0], slots[1]));
                }
            }
            assert!(seen.into_iter().all(|v| v));
            assert_eq!(start.physical, end.physical);
        }
    }
}
