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
    distance: Vec<Vec<usize>>,
    wires: &'a [Vec<usize>],
    groups: Vec<Group>,
    initial: Vec<usize>,
}

// Derive the same quantum-wire topological key as the upstream DAG while
// preserving each source instruction's index and ordered operands.
fn topological_order(width: usize, wires: &[Vec<usize>]) -> Vec<usize> {
    let mut next = vec![Vec::new(); wires.len()];
    let mut incoming = vec![0; wires.len()];
    let mut tail: Vec<Option<usize>> = vec![None; width];
    let mut ready = BinaryHeap::new();
    for (index, qubits) in wires.iter().enumerate() {
        for &qubit in qubits {
            if let Some(parent) = tail[qubit].replace(index) {
                next[parent].push(index);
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
        for &child in &next[index] {
            incoming[child] -= 1;
            if incoming[child] == 0 {
                ready.push(Reverse((&wires[child], child)));
            }
        }
    }
    result
}

impl<'a> Problem<'a> {
    fn new(graph: &'a [Vec<usize>], wires: &'a [Vec<usize>]) -> Option<Self> {
        Self::with_distances(graph, wires, distances(graph))
    }

    fn with_distances(
        graph: &'a [Vec<usize>],
        wires: &'a [Vec<usize>],
        distance: Vec<Vec<usize>>,
    ) -> Option<Self> {
        let mut groups: Vec<Group> = Vec::new();
        let mut initial = Vec::new();
        let mut last: Vec<Option<usize>> = vec![None; graph.len()];
        for index in topological_order(graph.len(), wires) {
            let pair = <[usize; 2]>::try_from(wires[index].as_slice()).ok();
            if pair.is_some_and(|[a, b]| distance[a][b] == usize::MAX) {
                return None;
            }
            let parents: Vec<_> = wires[index].iter().map(|&wire| last[wire]).collect();
            if let Some(Some(parent)) = parents.first() {
                if parents.iter().all(|node| node == &Some(*parent))
                    && (pair.is_none() || groups[*parent].pair.is_some())
                {
                    groups[*parent].operations.push(index);
                    continue;
                }
            }
            if pair.is_none() && parents.iter().all(Option::is_none) {
                initial.push(index);
                continue;
            }
            let group = groups.len();
            let mut incoming = 0;
            for parent in parents.into_iter().flatten() {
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

    fn drain_ready(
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
                self.emit_group(node, layout, events);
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

    fn trial(&self, seed: u64) -> Route {
        let width = self.graph.len();
        let mut rng = Pcg64Mcg::seed_from_u64(seed);
        let mut layout = Layout::identity(width);
        let mut events = Vec::new();
        let mut swaps = Vec::new();
        for &index in &self.initial {
            self.emit(index, &layout, &mut events);
        }
        let mut pending: Vec<_> = self.groups.iter().map(|group| group.incoming).collect();
        let mut visit = pending
            .iter()
            .enumerate()
            .filter_map(|(i, &count)| (count == 0).then_some(i))
            .collect();
        let mut front = Vec::new();
        self.drain_ready(
            &layout,
            &mut pending,
            &mut visit,
            &mut front,
            &mut events,
            None,
        );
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

        let mut search_steps = 0;
        let mut front_score = LayerScore::new(width);
        let mut future_score = LayerScore::new(width);
        let mut best = Vec::new();
        while !front.is_empty() {
            let front_pairs: Vec<_> = front
                .iter()
                .map(|&node| self.groups[node].pair.unwrap())
                .collect();
            let upcoming: Vec<_> = next
                .iter()
                .map(|&node| self.groups[node].pair.unwrap())
                .collect();
            let lookahead_weight = 0.5 / width as f64;
            let mut decay = vec![1.0_f64; width];
            let mut selected = Vec::new();
            let before = swaps.len();
            for _ in 0..=10 * width {
                front_score.update(&front_pairs, &layout, &self.distance);
                future_score.update(&upcoming, &layout, &self.distance);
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
                        let score = (base + delta) * decay[a].max(decay[b]);
                        if score < minimum - 1e-10 {
                            minimum = score;
                            best.clear();
                        }
                        if (score - minimum).abs() <= 1e-10 {
                            best.push((a, b));
                        }
                    }
                }
                let &(a, b) = best
                    .choose(&mut rng)
                    .expect("blocked gate has a connected endpoint");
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
            }
            if selected.is_empty() {
                for swap in swaps.drain(before..).rev() {
                    layout.swap(swap);
                }
                self.force_progress(&front, &mut layout, &mut swaps, &mut selected);
            }
            // Match the upstream DAG rebuild order for inserted SWAP operands.
            events.extend(swaps[before..].iter().map(|&(a, b)| (None, vec![b, a])));
            for node in selected {
                let index = front.iter().position(|&other| other == node).unwrap();
                front.swap_remove(index);
                self.emit_group(node, &layout, &mut events);
                self.satisfy(node, &mut pending, |child| visit.push_back(child));
            }
            self.drain_ready(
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
        (events, layout, swaps)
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

struct LayerScore {
    partner: Vec<Option<usize>>,
    total: f64,
}

impl LayerScore {
    fn new(width: usize) -> Self {
        Self {
            partner: vec![None; width],
            total: 0.0,
        }
    }

    fn update(&mut self, pairs: &[[usize; 2]], layout: &Layout, distance: &[Vec<usize>]) {
        self.partner.fill(None);
        self.total = 0.0;
        for &[a, b] in pairs {
            let (a, b) = (layout.physical[a], layout.physical[b]);
            self.partner[a] = Some(b);
            self.partner[b] = Some(a);
            self.total += distance[a][b] as f64;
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

pub(super) fn trial_routes<'a>(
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
            .map(move |seed| problem.trial(seed)),
    )
}

pub(super) fn route(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    seed: u64,
    trials: usize,
) -> Option<Route> {
    let mut best: Option<Route> = None;
    for candidate in trial_routes(graph, wires, seed, trials)? {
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
