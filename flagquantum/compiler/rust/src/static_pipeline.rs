//! Static, fully bound logical gates to a routed RX/RZ/CZ instruction stream.

use super::{
    compact_run, layout_restore, restored_lookahead_route, sabre, small_exact_route,
    two_qubit_blocks, unitary_synthesis, Rotation,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

pub(super) type Operand = (String, Vec<usize>, Vec<f64>);
type Edge = (usize, usize);
pub(super) type Unitaries = Option<Vec<(usize, unitary_synthesis::Matrix4)>>;
pub(super) type Gate = (u8, usize, usize, f64);
pub(super) type RouteRecord = (usize, u8, Vec<usize>, Vec<Gate>);
pub(super) type RoutedWord = (Vec<RouteRecord>, Vec<usize>);
pub(super) type Schedule = Vec<(usize, Vec<usize>)>;
pub(super) type Compilation = (Vec<RouteRecord>, Vec<usize>, Schedule);

pub(super) const RX: u8 = 0;
pub(super) const RZ: u8 = 1;
pub(super) const CZ: u8 = 2;

pub(super) enum RoutePreference {
    Auto,
    SabreTrace,
    SmallExact,
    RestoredLookahead,
}

pub(super) type Distances = std::sync::Arc<Vec<Vec<usize>>>;
type CachedGraph = (Vec<Vec<usize>>, Distances);

/// Reuse only exact adjacency matches. Keep one bounded graph per worker,
/// never the user's instructions, angle parameters, or final circuit.
pub(super) fn distances(graph: &[Vec<usize>]) -> Distances {
    thread_local! {
        static LAST: std::cell::RefCell<Option<CachedGraph>> = const { std::cell::RefCell::new(None) };
    }
    if graph.len() > 256 {
        return Distances::new(compute_distances(graph));
    }
    LAST.with(|entry| {
        let mut cached = entry.borrow_mut();
        if let Some((key, value)) = cached.as_ref() {
            if key == graph {
                return value.clone();
            }
        }
        let value = Distances::new(compute_distances(graph));
        *cached = Some((graph.to_vec(), value.clone()));
        value
    })
}

fn compute_distances(graph: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = graph.len();
    (0..n)
        .map(|start| {
            let mut distance = vec![usize::MAX; n];
            distance[start] = 0;
            let mut frontier = VecDeque::from([start]);
            while let Some(wire) = frontier.pop_front() {
                for &next in &graph[wire] {
                    if distance[next] == usize::MAX {
                        distance[next] = distance[wire] + 1;
                        frontier.push_back(next);
                    }
                }
            }
            distance
        })
        .collect()
}

#[derive(Clone)]
pub(super) struct Layout {
    pub(super) physical: Vec<usize>,
    pub(super) logical: Vec<usize>,
}

impl Layout {
    pub(super) fn identity(width: usize) -> Self {
        let wires: Vec<_> = (0..width).collect();
        Self {
            physical: wires.clone(),
            logical: wires,
        }
    }

    pub(super) fn swap(&mut self, (left, right): Edge) {
        self.physical.swap(self.logical[left], self.logical[right]);
        self.logical.swap(left, right);
    }
}

pub(super) fn restore(layout: &mut Layout, graph: &[Vec<usize>]) -> Vec<Edge> {
    let width = graph.len();
    let mut parent = vec![usize::MAX; width];
    for root in 0..width {
        if parent[root] != usize::MAX {
            continue;
        }
        parent[root] = root;
        let mut frontier = VecDeque::from([root]);
        while let Some(wire) = frontier.pop_front() {
            for &next in &graph[wire] {
                if parent[next] == usize::MAX {
                    parent[next] = wire;
                    frontier.push_back(next);
                }
            }
        }
    }
    let tree: Vec<Vec<_>> = graph
        .iter()
        .enumerate()
        .map(|(wire, neighbors)| {
            neighbors
                .iter()
                .copied()
                .filter(|&next| parent[wire] == next || parent[next] == wire)
                .collect()
        })
        .collect();
    let mut active = vec![true; width];
    let mut swaps = Vec::new();
    for _ in 0..width {
        let leaf = (0..width)
            .find(|&wire| {
                active[wire] && tree[wire].iter().filter(|&&next| active[next]).count() <= 1
            })
            .expect("a spanning forest always has a leaf");
        let start = layout.physical[leaf];
        if start != leaf {
            let mut predecessor = vec![usize::MAX; width];
            predecessor[leaf] = leaf;
            let mut frontier = VecDeque::from([leaf]);
            while let Some(wire) = frontier.pop_front() {
                if wire == start {
                    break;
                }
                for &next in &tree[wire] {
                    if active[next] && predecessor[next] == usize::MAX {
                        predecessor[next] = wire;
                        frontier.push_back(next);
                    }
                }
            }
            let mut position = start;
            while position != leaf {
                let step = predecessor[position];
                let edge = (position.min(step), position.max(step));
                swaps.push(edge);
                layout.swap(edge);
                position = step;
            }
        }
        active[leaf] = false;
    }
    swaps
}

fn rotations(wire: usize, sequence: &[Rotation]) -> Vec<Gate> {
    let shortened = compact_run(sequence.to_vec());
    shortened
        .as_deref()
        .unwrap_or(sequence)
        .iter()
        .filter(|(_, angle)| *angle != 0.0)
        .map(|&(about_x, angle)| (if about_x { RX } else { RZ }, wire, wire, angle))
        .collect()
}

fn controlled_x(left: usize, right: usize) -> Vec<Gate> {
    let h = [
        (RZ, right, right, FRAC_PI_2),
        (RX, right, right, FRAC_PI_2),
        (RZ, right, right, FRAC_PI_2),
    ];
    [h.as_slice(), &[(CZ, left, right, 0.0)], h.as_slice()].concat()
}

fn lower(name: &str, wires: &[usize], params: &[f64]) -> Option<Vec<Gate>> {
    match (name, wires, params) {
        ("rx", &[wire], &[theta]) => Some(vec![(RX, wire, wire, theta)]),
        ("rz", &[wire], &[theta]) => Some(vec![(RZ, wire, wire, theta)]),
        ("ry", &[wire], &[theta]) => Some(rotations(
            wire,
            &[(false, -FRAC_PI_2), (true, theta), (false, FRAC_PI_2)],
        )),
        ("u3", &[wire], &[theta, phi, lambda]) => Some(rotations(
            wire,
            &[
                (false, lambda - FRAC_PI_2),
                (true, theta),
                (false, phi + FRAC_PI_2),
            ],
        )),
        ("h", &[wire], []) => Some(rotations(
            wire,
            &[(false, FRAC_PI_2), (true, FRAC_PI_2), (false, FRAC_PI_2)],
        )),
        ("x", &[wire], []) => Some(vec![(RX, wire, wire, PI)]),
        ("cz", &[left, right], []) => Some(vec![(CZ, left, right, 0.0)]),
        ("cx", &[left, right], []) => Some(controlled_x(left, right)),
        ("swap", &[left, right], []) => Some(
            [
                controlled_x(left, right),
                controlled_x(right, left),
                controlled_x(left, right),
            ]
            .concat(),
        ),
        _ => None,
    }
}

#[pyfunction]
pub(super) fn cz_swap(left: usize, right: usize) -> Vec<Gate> {
    let round = [
        (RX, left, left, FRAC_PI_2),
        (RX, right, right, FRAC_PI_2),
        (CZ, left, right, 0.0),
    ];
    let mut gates = round.repeat(3);
    // The nine-gate equivalence implements -SWAP. A full turn restores the
    // exact sign without increasing the instruction count.
    gates[0].3 += TAU;
    gates
}

fn swap_record(anchor: usize, phase: u8, edge: Edge, use_sabre: bool) -> RouteRecord {
    let wires = vec![edge.0, edge.1];
    let gates = if use_sabre {
        cz_swap(edge.0, edge.1)
    } else {
        lower("swap", &wires, &[]).expect("a SWAP has two wires")
    };
    (anchor, phase, wires, gates)
}

pub(super) fn route_serial(
    graph: &[Vec<usize>],
    distance: &[Vec<usize>],
    wires: &[Vec<usize>],
    budget: usize,
    lookahead: Option<usize>,
) -> Option<sabre::Route> {
    let mut layout = Layout::identity(graph.len());
    let mut events = Vec::new();
    let mut swaps = Vec::new();
    for (index, operands) in wires.iter().enumerate() {
        if let [a, b] = operands.as_slice() {
            if distance[layout.physical[*a]][layout.physical[*b]] == usize::MAX {
                return None;
            }
            while distance[layout.physical[*a]][layout.physical[*b]] > 1 {
                if swaps.len() >= budget {
                    return None;
                }
                let (left, right) = (layout.physical[*a], layout.physical[*b]);
                let remaining = distance[left][right];
                // The persistent-layout candidate follows the first operand
                // along a shortest path before trying wider SABRE frontiers.
                let edge = if let Some(lookahead) = lookahead {
                    let options = graph[left]
                        .iter()
                        .filter(|&&next| distance[next][right] < remaining)
                        .map(|&next| (left, next))
                        .chain(
                            graph[right]
                                .iter()
                                .filter(|&&next| distance[left][next] < remaining)
                                .map(|&next| (right, next)),
                        );
                    options.min_by_key(|&(start, end)| {
                        let position = |wire| match layout.physical[wire] {
                            value if value == start => end,
                            value if value == end => start,
                            value => value,
                        };
                        let score: usize = wires[index + 1..]
                            .iter()
                            .filter_map(|future| match future.as_slice() {
                                [x, y] => {
                                    Some(distance[position(*x)][position(*y)].min(graph.len()))
                                }
                                _ => None,
                            })
                            .take(lookahead)
                            .sum();
                        (score, start, end)
                    })?
                } else {
                    let next = graph[left]
                        .iter()
                        .copied()
                        .find(|&next| distance[next][right] < remaining)?;
                    (left, next)
                };
                layout.swap(edge);
                swaps.push(edge);
                events.push((None, vec![edge.0, edge.1]));
            }
        }
        events.push((
            Some(index),
            operands.iter().map(|&wire| layout.physical[wire]).collect(),
        ));
    }
    Some((events, layout, swaps))
}

pub(super) fn restore_route(layout: &Layout, graph: &[Vec<usize>], swaps: &[Edge]) -> Vec<Edge> {
    if swaps.is_empty() {
        return Vec::new();
    }
    let restoration = restore(&mut layout.clone(), graph);
    if restoration.len() <= swaps.len() {
        restoration
    } else {
        swaps.iter().copied().rev().collect()
    }
}

pub(super) fn path_order(graph: &[Vec<usize>]) -> Option<Vec<usize>> {
    let mut q = graph.iter().position(|row| row.len() == 1)?;
    let mut path = Vec::with_capacity(graph.len());
    loop {
        if graph[q].len() > 2 {
            return None;
        }
        let next = graph[q].iter().find(|&v| Some(v) != path.last());
        path.push(q);
        let Some(&v) = next else {
            break;
        };
        q = v;
    }
    (path.len() == graph.len()).then_some(path)
}

fn route_for_device(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    budget: usize,
) -> Option<(sabre::Route, Vec<Edge>)> {
    route_candidates(graph, wires, budget, None)
}

fn route_candidates(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    budget: usize,
    mut tied: Option<&mut Vec<Vec<Edge>>>,
) -> Option<(sabre::Route, Vec<Edge>)> {
    // On a path, moving each end token home removes one inversion per
    // step. No shorter restoration exists, so A* cannot improve it.
    let distance = distances(graph);
    let path = path_order(graph).is_some();
    let persistent = route_serial(graph, &distance, wires, budget, None);
    if persistent.as_ref().is_some_and(|route| route.2.is_empty()) {
        // The first candidate wins a zero-cost tie.
        return persistent.map(|route| (route, Vec::new()));
    }
    let edges: Vec<_> = graph
        .iter()
        .enumerate()
        .flat_map(|(a, neighbors)| {
            neighbors
                .iter()
                .copied()
                .filter(move |&b| a < b)
                .map(move |b| (a, b))
        })
        .collect();
    let mut best = None;
    let mut best_cost = (usize::MAX, usize::MAX);
    let parallel = tied.is_some()
        && graph.len() >= 32
        && wires.len() >= 64
        && wires.len() <= 1024
        && graph.len() <= 256;
    let batch = if parallel {
        sabre::parallel_trials(graph, wires, 19, 20)?
    } else {
        Vec::new()
    };
    let trials = if parallel || tied.is_some() {
        None
    } else {
        Some(sabre::trial_routes::<true>(graph, wires, 19, 20)?)
    };
    let plans = if !parallel && tied.is_some() {
        Some(sabre::trial_routes::<false>(graph, wires, 19, 20)?)
    } else {
        None
    };
    let trials = batch
        .into_iter()
        .chain(trials.into_iter().flatten())
        .chain(plans.into_iter().flatten());
    // Extra deterministic routes participate only in restored automatic
    // planning. Fixed layout and artifact provenance keep their old order.
    let extra = tied.is_some() && graph.len() <= 16 && wires.len() <= 128;
    let lookahead = extra
        .then(|| restored_lookahead_route::route(graph, wires, budget))
        .flatten();
    let serial = [1, 4, 12]
        .into_iter()
        .filter(|_| extra)
        .filter_map(|h| route_serial(graph, &distance, wires, budget, Some(h)));
    // Distinct SABRE paths often finish in the same layout on sparse
    // graphs. A bounded search miss is reusable only at the same cutoff.
    let mut searches = std::collections::HashMap::new();
    for route in persistent
        .into_iter()
        .chain(trials)
        .chain(lookahead)
        .chain(serial)
    {
        let (_, layout, swaps) = &route;
        let forward = swaps.len();
        let lower = layout_restore::lower_bound(&layout.logical, &distance);
        if forward + lower > budget
            || forward + lower > best_cost.0
            || (tied.is_none() && (forward + lower, forward) >= best_cost)
        {
            continue;
        }
        let mut restoration = restore_route(layout, graph, swaps);
        if !path && graph.len() <= layout_restore::MAX_EXACT_WIDTH {
            // A closed trace is an even permutation. To tie the current
            // winner the suffix may spend at most the remaining budget.
            let ceiling = budget.min(best_cost.0);
            let available = (ceiling & !1).saturating_sub(forward);
            let limit = restoration.len().min(available.saturating_add(1));
            if lower < limit {
                let key = (layout.logical.clone(), limit);
                let result = searches.entry(key).or_insert_with(|| {
                    layout_restore::shorter_restore(&layout.logical, &edges, &distance, limit)
                });
                if let Some(shorter) = result {
                    restoration.clone_from(shorter);
                }
            }
        }
        let cost = (forward + restoration.len(), forward);
        if let Some(options) = tied.as_deref_mut() {
            if cost.0 <= budget && cost.0 <= best_cost.0 {
                if cost.0 < best_cost.0 {
                    options.clear();
                }
                let candidate: Vec<_> = swaps.iter().chain(&restoration).copied().collect();
                if !options.contains(&candidate) {
                    options.push(candidate);
                }
            }
        }
        if cost.0 <= budget && cost < best_cost {
            best_cost = cost;
            best = Some((route, restoration));
            if cost.0 == 0 {
                break;
            }
        }
    }
    best
}

// Plan the grouped interactions, then project the layout back onto each
// original instruction. The single-source topology evidence remains valid.
fn route_source_blocks(
    graph: &[Vec<usize>],
    instructions: &[Operand],
    budget: usize,
) -> Option<(sabre::Route, Vec<Edge>)> {
    let (blocks, untouched) = two_qubit_blocks::Members::collect(graph.len(), instructions);
    let groups =
        two_qubit_blocks::verified_partition(graph.len(), instructions, &blocks, &untouched)?;
    let interaction_wires: Vec<_> = groups
        .iter()
        .map(|group| {
            let mut pair = group
                .iter()
                .map(|&index| &instructions[index].1)
                .find(|wires| wires.len() == 2)
                .unwrap_or(&instructions[group[0]].1)
                .clone();
            if group.len() > 1 {
                pair.sort_unstable();
            }
            pair
        })
        .collect();
    let ((planned, layout, swaps), restoration) =
        route_for_device(graph, &interaction_wires, budget)?;
    let mut events = Vec::with_capacity(instructions.len() + swaps.len());
    for (group, physical) in planned {
        if let Some(group) = group {
            let logical = &interaction_wires[group];
            for &index in groups[group] {
                let mapped = instructions[index]
                    .1
                    .iter()
                    .map(|wire| physical[usize::from(logical[0] != *wire)])
                    .collect();
                events.push((Some(index), mapped));
            }
        } else {
            events.push((None, physical));
        }
    }
    Some(((events, layout, swaps), restoration))
}

fn lower_route(
    instructions: &[Operand],
    use_sabre: bool,
    matrix_words: &[Option<Vec<Gate>>],
    (events, layout, _): sabre::Route,
    restoration: Vec<Edge>,
) -> Option<(Vec<RouteRecord>, Vec<usize>)> {
    let mut records = Vec::new();
    let mut before_gate = Vec::new();
    let mut anchor = 0;
    for (index, physical) in events {
        if let Some(index) = index {
            anchor = index;
            records.extend(
                before_gate
                    .drain(..)
                    .map(|edge| swap_record(index, 1, edge, use_sabre)),
            );
            let gates = native_word(
                &instructions[index],
                &physical,
                matrix_words[index].as_deref(),
                use_sabre,
            )?;
            records.push((index, 0, physical, gates));
        } else {
            before_gate.push((physical[0], physical[1]));
        }
    }
    records.extend(
        restoration
            .into_iter()
            .map(|edge| swap_record(anchor, 2, edge, use_sabre)),
    );
    Some((records, layout.physical))
}

pub(super) fn native_word(
    (name, _, params): &Operand,
    physical: &[usize],
    matrix_word: Option<&[Gate]>,
    use_sabre: bool,
) -> Option<Vec<Gate>> {
    if let Some(local) = matrix_word {
        Some(
            local
                .iter()
                .map(|&(opcode, a, b, theta)| (opcode, physical[a], physical[b], theta))
                .collect(),
        )
    } else if use_sabre && name == "swap" {
        match physical {
            [a, b] => Some(cz_swap(*a, *b)),
            _ => None,
        }
    } else {
        lower(name, physical, params)
    }
}

pub(super) fn schedule(width: usize, records: &[RouteRecord]) -> Schedule {
    schedule_native(width, records.iter().flat_map(|(_, _, _, word)| word))
}

pub(super) fn schedule_native<'a>(
    width: usize,
    gates: impl IntoIterator<Item = &'a Gate>,
) -> Schedule {
    let mut last: Vec<Option<usize>> = vec![None; width];
    let mut result: Schedule = Vec::new();
    for &(opcode, left, right, _) in gates {
        let mut previous = Vec::new();
        previous.extend(last[left]);
        if opcode == CZ {
            previous.extend(last[right]);
            previous.sort_unstable();
            previous.dedup();
        }
        let layer = previous
            .iter()
            .map(|&index| result[index].0 + 1)
            .max()
            .unwrap_or(0);
        let index = result.len();
        result.push((layer, previous));
        last[left] = Some(index);
        if opcode == CZ {
            last[right] = Some(index);
        }
    }
    result
}

/// Return routed source groups, native leaves, and a deterministic ASAP schedule.
#[pyfunction(signature = (width, edges, instructions, routing_budget, use_sabre=false, unitaries=None, project_source_blocks=true, prefer_sabre_trace=false))]
pub(super) fn compile_static_rx_rz_cz(
    width: usize,
    edges: Vec<Edge>,
    instructions: Vec<Operand>,
    routing_budget: usize,
    use_sabre: bool,
    unitaries: Unitaries,
    project_source_blocks: bool,
    prefer_sabre_trace: bool,
) -> PyResult<Compilation> {
    compile_static(
        width,
        edges,
        instructions,
        routing_budget,
        use_sabre,
        unitaries,
        project_source_blocks,
        if prefer_sabre_trace {
            RoutePreference::SabreTrace
        } else {
            RoutePreference::Auto
        },
    )
}

fn compile_static(
    width: usize,
    edges: Vec<Edge>,
    instructions: Vec<Operand>,
    routing_budget: usize,
    use_sabre: bool,
    unitaries: Unitaries,
    project_source_blocks: bool,
    preference: RoutePreference,
) -> PyResult<Compilation> {
    let graph = checked_graph(width, edges)?;
    let matrix_words = checked_unitaries(width, &instructions, use_sabre, unitaries)?;
    let (records, before_restore) = route_static_word(
        &graph,
        &instructions,
        &matrix_words,
        routing_budget,
        use_sabre,
        project_source_blocks,
        preference,
    )?;
    let layers = schedule(width, &records);
    Ok((records, before_restore, layers))
}

pub(super) fn route_static_word(
    graph: &[Vec<usize>],
    instructions: &[Operand],
    matrix_words: &[Option<Vec<Gate>>],
    routing_budget: usize,
    use_sabre: bool,
    project_source_blocks: bool,
    preference: RoutePreference,
) -> PyResult<RoutedWord> {
    let wires: Vec<_> = instructions
        .iter()
        .map(|(_, wires, _)| wires.clone())
        .collect();
    let routed = if use_sabre {
        let planned = match preference {
            RoutePreference::SabreTrace => sabre::route(graph, &wires, 19, 20).and_then(|route| {
                let restoration = restore_route(&route.1, graph, &route.2);
                (route.2.len() + restoration.len() <= routing_budget)
                    .then_some((route, restoration))
            }),
            RoutePreference::SmallExact => small_exact_route::route(graph, &wires, routing_budget),
            RoutePreference::RestoredLookahead => {
                restored_lookahead_route::route(graph, &wires, routing_budget).and_then(|route| {
                    let restoration = restore_route(&route.1, graph, &route.2);
                    (route.2.len() + restoration.len() <= routing_budget)
                        .then_some((route, restoration))
                })
            }
            RoutePreference::Auto
                if project_source_blocks && matrix_words.iter().all(Option::is_none) =>
            {
                two_qubit_blocks::validate(graph.len(), instructions)?;
                route_source_blocks(graph, instructions, routing_budget)
            }
            RoutePreference::Auto => route_for_device(graph, &wires, routing_budget),
        };
        planned.and_then(|(route, restoration)| {
            lower_route(instructions, use_sabre, matrix_words, route, restoration)
        })
    } else {
        let distance = distances(graph);
        [0, 4, 12, 24]
            .into_iter()
            .filter_map(|lookahead| {
                route_serial(graph, &distance, &wires, routing_budget, Some(lookahead))
            })
            .filter_map(|route| {
                let restoration = restore_route(&route.1, graph, &route.2);
                if route.2.len() + restoration.len() > routing_budget {
                    return None;
                }
                lower_route(instructions, use_sabre, matrix_words, route, restoration)
            })
            .min_by_key(|(records, _)| records.len())
    };
    routed.ok_or_else(|| PyValueError::new_err("static circuit cannot be routed within budget"))
}

pub(super) fn checked_graph(width: usize, edges: Vec<Edge>) -> PyResult<Vec<Vec<usize>>> {
    let mut graph = vec![Vec::new(); width];
    for (left, right) in edges {
        if left == right || left >= width || right >= width {
            return Err(PyValueError::new_err("invalid static coupling edge"));
        }
        graph[left].push(right);
        graph[right].push(left);
    }
    for neighbors in &mut graph {
        neighbors.sort_unstable();
        neighbors.dedup();
    }
    Ok(graph)
}

pub(super) fn checked_unitaries(
    width: usize,
    instructions: &[Operand],
    use_sabre: bool,
    unitaries: Unitaries,
) -> PyResult<Vec<Option<Vec<Gate>>>> {
    for (_, wires, params) in instructions {
        if !(1..=2).contains(&wires.len())
            || wires.iter().any(|&wire| wire >= width)
            || (wires.len() == 2 && wires[0] == wires[1])
            || params.iter().any(|angle| !angle.is_finite())
        {
            return Err(PyValueError::new_err("invalid bound static instruction"));
        }
    }
    let mut matrix_words = vec![None; instructions.len()];
    for (index, matrix) in unitaries.into_iter().flatten() {
        let valid = use_sabre
            && instructions
                .get(index)
                .is_some_and(|(opcode, wires, params)| {
                    opcode == "unitary" && wires.len() == 2 && params.is_empty()
                });
        if !valid || matrix_words[index].is_some() {
            return Err(PyValueError::new_err("invalid static unitary operand"));
        }
        let synthesis = unitary_synthesis::synthesize(matrix).ok_or_else(|| {
            PyValueError::new_err(format!(
                "static CZ synthesis could not verify operand {index}"
            ))
        })?;
        matrix_words[index] = Some(unitary_synthesis::compact_block_word(matrix, synthesis));
    }
    Ok(matrix_words)
}

// If two tokens cross twice without being used in between, omitting
// both exchanges only interchanges their names inside that interval.
// Invalidate other open intervals for either token after each removal.
struct IdleCrossings {
    last: Vec<usize>,
    previous: Vec<usize>,
    skip: Vec<bool>,
}

impl IdleCrossings {
    fn cross(&mut self, a: usize, b: usize, offset: usize) {
        let slot = a.min(b) * self.last.len() + a.max(b);
        let start = self.previous[slot];
        if start != 0 && start > self.last[a].max(self.last[b]) {
            self.skip[start - 1] = true;
            self.skip[offset] = true;
            self.last[a] = offset + 1;
            self.last[b] = offset + 1;
        }
        self.previous[slot] = offset + 1;
    }
}

fn prune_idle(graph: &[Vec<usize>], ops: &[Vec<usize>], route: &mut Vec<Edge>) {
    let width = graph.len();
    let mut state = IdleCrossings {
        last: vec![0; width],
        previous: vec![0; width * width],
        skip: vec![false; route.len()],
    };
    let depth = replay_depth(graph, ops, route, None, Some(&mut state), None);
    if !state.skip.contains(&true) {
        return;
    }
    let trial: Vec<_> = route
        .iter()
        .zip(state.skip)
        .filter_map(|(&edge, skip)| (!skip).then_some(edge))
        .collect();
    if depth != usize::MAX && closed_depth(graph, ops, &trial) <= depth {
        *route = trial;
    }
}

// Replay the same per-wire dependency frontier as _emit_refined_trace.
// All ready local gates commute across disjoint wires. Once the frontier
// stalls, only a SWAP can enable another interaction. Include terminal
// restoration even after the last source operation has been scheduled.
fn closed_depth(graph: &[Vec<usize>], ops: &[Vec<usize>], swaps: &[Edge]) -> usize {
    replay_depth(graph, ops, swaps, None, None, None)
}

// A SWAP moves the state together with its pending local operations.
// Fill spare layers on the earlier endpoint without delaying the exchange.
// Drain in source order before a two-wire operation or at the output.
pub(super) type Timing = (Vec<usize>, Vec<Vec<usize>>, Vec<usize>, Vec<usize>);
struct LocalSchedule {
    defer_pair: Option<usize>,
    cuts: Vec<usize>,
    exchanges: usize,
    queues: Vec<VecDeque<usize>>,
    layers: Vec<usize>,
    sequence: Vec<usize>,
    placements: Vec<Vec<usize>>,
    offsets: Vec<usize>,
    anchors: Vec<usize>,
    first: usize,
}
impl LocalSchedule {
    // Pass zero output slots for scoring without materializing placements.
    fn new(width: usize, count: usize) -> Self {
        Self {
            defer_pair: None,
            cuts: Vec::new(),
            exchanges: 0,
            queues: vec![VecDeque::new(); width],
            layers: vec![0; width],
            sequence: Vec::with_capacity(count),
            placements: vec![Vec::new(); count],
            offsets: Vec::new(),
            anchors: Vec::new(),
            first: 0,
        }
    }
    fn drain(&mut self, wire: usize, limit: usize) {
        while self.layers[wire] < limit {
            let Some(i) = self.queues[wire].pop_front() else {
                break;
            };
            if !self.placements.is_empty() {
                self.placements[i].push(wire);
                self.sequence.push(i);
            }
            self.layers[wire] += 1;
        }
    }
    fn pair(&mut self, a: usize, b: usize) {
        self.layers[a] = self.layers[a].max(self.layers[b]) + 1;
        self.layers[b] = self.layers[a];
    }
    fn place(&mut self, i: usize, wires: &[usize], layout: &Layout) {
        let a = layout.physical[wires[0]];
        if wires.len() == 1 {
            self.queues[a].push_back(i);
            return;
        }
        let b = layout.physical[wires[1]];
        self.drain(a, usize::MAX);
        self.drain(b, usize::MAX);
        if self.placements.is_empty() {
            self.cuts.push(self.exchanges);
        } else {
            self.placements[i] = vec![a, b];
            self.sequence.push(i);
        }
        self.pair(a, b);
    }
    fn exchange(&mut self, a: usize, b: usize) {
        self.drain(a, self.layers[b]);
        self.drain(b, self.layers[a]);
        self.pair(a, b);
        self.queues.swap(a, b);
        self.exchanges += 1;
        if self.placements.is_empty() {
            return;
        }
        self.offsets.push(self.sequence.len());
        // The earliest unissued source is on the dependency frontier.
        while self.first < self.placements.len() && !self.placements[self.first].is_empty() {
            self.first += 1;
        }
        self.anchors.push(if self.first == self.placements.len() {
            self.sequence.last().copied().unwrap_or(0)
        } else {
            self.first
        });
        if self.defer_pair.is_some() {
            self.drain(a, usize::MAX);
            self.drain(b, usize::MAX);
        }
    }
}

#[pyfunction]
pub(super) fn retime_closed_trace(
    py: Python<'_>,
    width: usize,
    edges: Vec<Edge>,
    ops: Vec<Vec<usize>>,
    swaps: Vec<Edge>,
) -> PyResult<Option<Timing>> {
    if ops.iter().any(|w| {
        !matches!(w.len(), 1 | 2) || w.iter().any(|&q| q >= width) || (w.len() == 2 && w[0] == w[1])
    }) {
        return Err(PyValueError::new_err("invalid scheduling operand"));
    }
    let graph = checked_graph(width, edges)?;
    py.detach(move || {
        let mut slots: Vec<_> = (0..width).collect();
        for &(a, b) in &swaps {
            if a >= width || graph[a].binary_search(&b).is_err() {
                return Err(PyValueError::new_err("invalid scheduling edge"));
            }
            slots.swap(a, b);
        }
        if slots.iter().copied().ne(0..width) {
            return Err(PyValueError::new_err("unrestored schedule"));
        }
        Ok(retime_route(&graph, &ops, &swaps))
    })
}

// A forward replay commits an adjacent interaction immediately. Replaying
// from the other endpoint can move that interaction past an exchange,
// freeing earlier layers for independent work. Relabel the reversed
// operands by their final slots so replay still starts at identity.
pub(super) fn retime_manual_route(
    graph: &[Vec<usize>],
    ops: &[Vec<usize>],
    swaps: &[Edge],
) -> Option<Timing> {
    let width = graph.len();
    let count = ops.len();
    let mut forward = LocalSchedule::new(width, count);
    let eager = replay_depth(graph, ops, swaps, None, None, Some(&mut forward));
    if eager == usize::MAX {
        return None;
    }
    let finish = |plan: &mut LocalSchedule| {
        for q in 0..width {
            plan.drain(q, usize::MAX);
        }
        plan.layers.iter().copied().max().unwrap_or(0)
    };
    let mut delayed = finish(&mut forward);
    // A ready pair can serialize a local gate with both halves of a
    // round trip. On short wide routes try leaving one initial interaction
    // queued until a swap touches it. Replay rejects stranded interactions.
    if width > 6 && swaps.len() <= width && ops.iter().any(|op| op.len() == 1) {
        for &index in &forward.sequence[..forward.offsets[0]] {
            if ops[index].len() != 2 {
                continue;
            }
            let mut trial = LocalSchedule::new(width, count);
            trial.defer_pair = Some(index);
            if replay_depth(graph, ops, swaps, None, None, Some(&mut trial)) != usize::MAX
                && finish(&mut trial) < delayed.min(eager)
            {
                forward = trial;
                delayed = finish(&mut forward);
                break;
            }
        }
    }
    let mut slots: Vec<_> = (0..width).collect();
    let reverse: Vec<_> = swaps.iter().rev().copied().collect();
    for &(a, b) in &reverse {
        slots.swap(a, b);
    }
    let operands: Vec<Vec<_>> = ops
        .iter()
        .rev()
        .map(|w| w.iter().map(|&q| slots[q]).collect())
        .collect();
    let mut back = LocalSchedule::new(width, count);
    if replay_depth(graph, &operands, &reverse, None, None, Some(&mut back)) != usize::MAX
        && finish(&mut back) < delayed.min(eager)
    {
        back.placements.reverse();
        return Some((
            back.sequence
                .into_iter()
                .rev()
                .map(|i| count - 1 - i)
                .collect(),
            back.placements,
            back.offsets.into_iter().rev().map(|i| count - i).collect(),
            back.anchors
                .into_iter()
                .rev()
                .map(|i| count - 1 - i)
                .collect(),
        ));
    }
    (delayed < eager).then_some((
        forward.sequence,
        forward.placements,
        forward.offsets,
        forward.anchors,
    ))
}

// Callers validate graph, operands and the required endpoints before replay.
pub(super) fn retime_route(
    graph: &[Vec<usize>],
    ops: &[Vec<usize>],
    swaps: &[Edge],
) -> Option<Timing> {
    let width = graph.len();
    let mut plan = LocalSchedule::new(width, ops.len());
    let depth = replay_depth(graph, ops, swaps, None, None, Some(&mut plan));
    if depth == usize::MAX {
        return None;
    }
    for q in 0..width {
        plan.drain(q, usize::MAX);
    }
    if plan.layers.into_iter().max().unwrap_or(0) >= depth {
        return None;
    }
    Some((plan.sequence, plan.placements, plan.offsets, plan.anchors))
}

fn replay_depth(
    graph: &[Vec<usize>],
    ops: &[Vec<usize>],
    swaps: &[Edge],
    mut terminal: Option<&mut usize>,
    mut pruning: Option<&mut IdleCrossings>,
    mut timing: Option<&mut LocalSchedule>,
) -> usize {
    let mut remaining = ops.len();
    let mut layout = Layout::identity(graph.len());
    let mut layers = vec![0; graph.len()];
    let mut queues = vec![VecDeque::new(); graph.len()];
    for (index, wires) in ops.iter().enumerate() {
        for &q in wires {
            queues[q].push_back(index);
        }
    }
    let mut ready: Vec<usize> = (0..graph.len()).collect();
    for (offset, step) in swaps.iter().copied().map(Some).chain([None]).enumerate() {
        while let Some(wire) = ready.pop() {
            let Some(&index) = queues[wire].front() else {
                continue;
            };
            if offset == 0
                && timing
                    .as_ref()
                    .is_some_and(|plan| plan.defer_pair == Some(index))
            {
                continue;
            }
            let wires = &ops[index];
            let a = layout.physical[wires[0]];
            let mut depth = layers[a];
            if wires.len() == 2 {
                let b = layout.physical[wires[1]];
                if queues[wires[0]].front() != queues[wires[1]].front()
                    || graph[a].binary_search(&b).is_err()
                {
                    continue;
                }
                depth = depth.max(layers[b]);
            }
            if let Some(state) = pruning.as_mut() {
                for &q in wires {
                    state.last[q] = offset;
                }
            }
            if let Some(plan) = timing.as_mut() {
                plan.place(index, wires, &layout);
            }
            remaining -= 1;
            for &q in wires {
                layers[layout.physical[q]] = depth + 1;
                queues[q].pop_front();
                ready.push(q);
            }
        }
        if remaining == 0 {
            if let Some(cut) = terminal.take() {
                *cut = offset;
            }
        }
        if let Some((a, b)) = step {
            if let Some(plan) = timing.as_mut() {
                plan.exchange(a, b);
            }
            if let Some(state) = pruning.as_mut() {
                state.cross(layout.logical[a], layout.logical[b], offset);
            }
            layers[a] = layers[a].max(layers[b]) + 1;
            layers[b] = layers[a];
            layout.swap((a, b));
            ready.extend([layout.logical[a], layout.logical[b]]);
        }
    }
    if queues.iter().any(|q| !q.is_empty()) {
        return usize::MAX;
    }
    layers.into_iter().max().unwrap_or(0)
}

// Consecutive transpositions on intersecting edges obey ABA = BAB.
// Both schedules have the same final permutation. Replay all intermediate
// source interactions before accepting a move, since not every reordering
// still visits the required physical edges.
fn greedy_depth(graph: &[Vec<usize>], ops: &[Vec<usize>], route: &mut [Edge]) {
    let canonical = |(a, b): Edge| (a.min(b), a.max(b));
    let mut score = closed_depth(graph, ops, route);
    for i in 0..route.len().saturating_sub(2) {
        let a = canonical(route[i]);
        let b = canonical(route[i + 1]);
        if a != canonical(route[i + 2])
            || a == b
            || !(a.0 == b.0 || a.0 == b.1 || a.1 == b.0 || a.1 == b.1)
        {
            continue;
        }
        let previous = [route[i], route[i + 1], route[i + 2]];
        route[i..i + 3].copy_from_slice(&[b, a, b]);
        let depth = closed_depth(graph, ops, route);
        if depth < score {
            score = depth;
        } else {
            route[i..i + 3].copy_from_slice(&previous);
        }
    }
}

// Search across plateaus while keeping the greedy result as a fallback.
// Each move preserves the final permutation. Replay rejects schedules that
// would skip a required interaction in the middle of a restored route.
fn refine_depth(graph: &[Vec<usize>], ops: &[Vec<usize>], route: &mut [Edge]) {
    greedy_depth(graph, ops, route);
    if route.len() < 2 || route.len() > 32 || graph.len() > 10 || ops.len() > 128 {
        return;
    }
    let mut best = closed_depth(graph, ops, route);
    let mut beam = vec![route.to_vec()];
    let mut seen = std::collections::HashSet::from([route.to_vec()]);
    let canonical = |(a, b): Edge| (a.min(b), a.max(b));
    for _ in 0..3 {
        let mut next = Vec::new();
        for path in beam {
            for i in 0..path.len() - 1 {
                let a = canonical(path[i]);
                let b = canonical(path[i + 1]);
                let mut visit = |window: &[Edge]| {
                    let mut trial = path.clone();
                    trial[i..i + window.len()].copy_from_slice(window);
                    if !seen.insert(trial.clone()) {
                        return;
                    }
                    let depth = closed_depth(graph, ops, &trial);
                    if depth < best {
                        best = depth;
                        route.copy_from_slice(&trial);
                    }
                    if depth != usize::MAX {
                        next.push((depth, trial));
                    }
                };
                if a == b {
                    // An out-and-back detour can use either endpoint's neighbors.
                    for q in [a.0, a.1] {
                        for &r in &graph[q] {
                            let edge = canonical((q, r));
                            if edge != a {
                                visit(&[edge, edge]);
                            }
                        }
                    }
                } else if a.0 != b.0 && a.1 != b.0 && a.0 != b.1 && a.1 != b.1 {
                    visit(&[b, a]);
                } else if path.get(i + 2).copied().map(canonical) == Some(a) {
                    visit(&[b, a, b]);
                }
                if seen.len() >= 48 {
                    return;
                }
            }
        }
        next.sort_unstable();
        beam = next.into_iter().take(3).map(|(_, p)| p).collect();
        if beam.is_empty() {
            break;
        }
    }
}

fn restore_star(layout: &mut Layout, center: usize, reverse: bool, trial: &mut Vec<Edge>) {
    for i in 0..layout.logical.len() {
        let leaf = if reverse {
            layout.logical.len() - 1 - i
        } else {
            i
        };
        if layout.logical[leaf] == leaf {
            continue;
        }
        loop {
            let target = layout.logical[center];
            let q = if target == center { leaf } else { target };
            let edge = (center.min(q), center.max(q));
            trial.push(edge);
            layout.swap(edge);
            if layout.logical[center] == center {
                break;
            }
        }
    }
}

// On a star all interactions are incident to the token at the hub.
// Explore sequences of hub tokens. The masks encode pending gates and
// their earlier uses of each wire, so each visit consumes a maximal run.
fn star_routes(
    graph: &[Vec<usize>],
    source: &[Vec<usize>],
    pairs: &[Vec<usize>],
    route: &mut Vec<Edge>,
    center: usize,
) {
    let n = graph.len();
    let mut uses = vec![0u64; n];
    let mut deps = Vec::new();
    for (i, w) in pairs.iter().enumerate() {
        deps.push(uses[w[0]] | uses[w[1]]);
        for &q in w {
            uses[q] |= 1 << i;
        }
    }
    let visit = |mut pending: u64, q: usize| {
        let mut gates = pending & uses[q];
        while gates != 0 {
            let i = gates.trailing_zeros() as usize;
            if deps[i] & pending != 0 {
                break;
            }
            pending &= !(1 << i);
            gates &= gates - 1;
        }
        pending
    };
    let mut depth = closed_depth(graph, source, route);
    let all = u64::MAX >> (64 - pairs.len());
    let mut beam = vec![(visit(all, center), Layout::identity(n), Vec::new())];
    while !beam.is_empty() {
        let mut next = Vec::new();
        for (pending, layout, path) in beam {
            if path.len() >= route.len() {
                continue;
            }
            for q in 0..n {
                let left = visit(pending, q);
                if left == pending {
                    continue;
                }
                let mut state = layout.clone();
                let mut trial = path.clone();
                let edge = (center, state.physical[q]);
                state.swap(edge);
                trial.push(edge);
                let mut restored = state.clone();
                let mut tail = Vec::new();
                restore_star(&mut restored, center, false, &mut tail);
                let cost = trial.len() + tail.len();
                if cost > route.len() {
                    continue;
                }
                if left == 0 {
                    trial.extend(tail);
                    let d = closed_depth(graph, source, &trial);
                    if d <= depth && (cost, d) < (route.len(), depth) {
                        *route = trial;
                        depth = d;
                    }
                } else {
                    next.push((left.count_ones() as usize + cost, left, state, trial));
                }
            }
        }
        next.sort_by_key(|r| r.0);
        let mut seen = std::collections::HashSet::new();
        beam = next
            .into_iter()
            .filter(|(_, left, state, _)| seen.insert((*left, state.logical[center])))
            .take(16)
            .map(|(_, left, state, path)| (left, state, path))
            .collect();
    }
}

// Rebuild only the part after the last interaction. Schedule a maximal
// matching of mutually beneficial exchanges per layer. If no such exchange
// exists, finish with a legal spanning-tree restoration. Replaying the entire
// trace accounts for overlap with earlier operations on disjoint wires.
fn refine_restoration(graph: &[Vec<usize>], ops: &[Vec<usize>], route: &mut Vec<Edge>) {
    let mut cut = route.len();
    let mut depth = replay_depth(graph, ops, route, Some(&mut cut), None, None);
    if depth == usize::MAX || route.len() - cut < 2 {
        return;
    }
    let mut start = Layout::identity(graph.len());
    for &edge in &route[..cut] {
        start.swap(edge);
    }
    let distance = distances(graph);
    // Paths admit a parallel odd/even sort. At a star, place the
    // center token directly at home, opening a new cycle only when necessary.
    let line = path_order(graph);
    let hub = graph
        .iter()
        .position(|neighbors| neighbors.len() + 1 == graph.len());
    for reverse in [false, true] {
        let mut layout = start.clone();
        let mut trial = route[..cut].to_vec();
        if let Some(path) = &line {
            trial.extend(super::device_word::parallel_restore(
                path,
                &layout.logical,
                usize::from(reverse),
            ));
        } else if let Some(center) = hub {
            restore_star(&mut layout, center, reverse, &mut trial);
        } else {
            let mut busy = vec![false; graph.len()];
            loop {
                busy.fill(false);
                let before = trial.len();
                for k in 0..graph.len() {
                    let a = if reverse { graph.len() - 1 - k } else { k };
                    if busy[a] || layout.logical[a] == a {
                        continue;
                    }
                    for &b in &graph[a] {
                        let (x, y) = (layout.logical[a], layout.logical[b]);
                        if !busy[b]
                            && distance[b][x] < distance[a][x]
                            && distance[a][y] < distance[b][y]
                        {
                            let edge = (a.min(b), a.max(b));
                            trial.push(edge);
                            busy[a] = true;
                            busy[b] = true;
                            layout.swap(edge);
                            break;
                        }
                    }
                }
                if trial.len() == before || trial.len() >= route.len() {
                    break;
                }
            }
            if trial.len() + layout_restore::lower_bound(&layout.logical, &distance) > route.len() {
                continue;
            }
            if let Some(extra) = layout_restore::cycle_restore(
                &mut layout.clone(),
                graph,
                &distance,
                reverse,
                route.len() - trial.len(),
            ) {
                let mut candidate = trial.clone();
                candidate.extend(extra);
                if candidate.len() <= route.len() {
                    let score = closed_depth(graph, ops, &candidate);
                    if score <= depth && (candidate.len(), score) < (route.len(), depth) {
                        *route = candidate;
                        depth = score;
                    }
                }
            }
            trial.extend(restore(&mut layout, graph));
        }
        if trial.len() > route.len() || trial == *route {
            continue;
        }
        let score = closed_depth(graph, ops, &trial);
        if score <= depth && (trial.len(), score) < (route.len(), depth) {
            *route = trial;
            depth = score;
        }
    }
}

// Compare complete, restored schedules, including single-wire dependencies.
// Keep the original route if reducing SWAPs would increase critical depth.
fn balance_routes(
    graph: &[Vec<usize>],
    source: &[Vec<usize>],
    pairs: &[Vec<usize>],
    winner: &mut Vec<Edge>,
) {
    let distance = distances(graph);
    let line = path_order(graph);
    let mut depth = closed_depth(graph, source, winner);
    let mut order = pairs.to_vec();
    for reverse in [false, true] {
        if reverse {
            order.reverse();
        }
        let Some(trials) = sabre::balanced_trials(graph, &order, line.as_deref()) else {
            return;
        };
        for (_, layout, mut swaps) in trials {
            let lower = layout_restore::lower_bound(&layout.logical, &distance);
            if swaps.len() + lower > winner.len() {
                continue;
            }
            let remaining = winner.len() - swaps.len();
            let restore = if let Some(path) = &line {
                super::device_word::parallel_restore(path, &layout.logical, 0)
            } else {
                let Some(end) = layout_restore::cycle_restore(
                    &mut layout.clone(),
                    graph,
                    &distance,
                    reverse,
                    remaining,
                ) else {
                    continue;
                };
                end
            };
            if restore.len() > remaining {
                continue;
            }
            swaps.extend(restore);
            if reverse {
                swaps.reverse();
            }
            let score = closed_depth(graph, source, &swaps);
            if score <= depth && (swaps.len(), score) < (winner.len(), depth) {
                *winner = swaps;
                depth = score;
            }
        }
    }
}

// Between consecutive interactions the only constraint on a line is the
// final permutation. Odd-even transposition sort realizes it with the
// inversion minimum, while giving disjoint exchanges room to overlap.
fn parallel_segments(
    graph: &[Vec<usize>],
    ops: &[Vec<usize>],
    route: &mut Vec<Edge>,
    path: &[usize],
) {
    let width = graph.len();
    let mut plan = LocalSchedule::new(width, 0);
    let eager = replay_depth(graph, ops, route, None, None, Some(&mut plan));
    for q in 0..width {
        plan.drain(q, usize::MAX);
    }
    if eager == usize::MAX {
        return;
    }
    let mut best = eager.min(*plan.layers.iter().max().unwrap());
    plan.cuts.push(route.len());
    plan.cuts.dedup();
    // Bound the search at two parity choices for each of eight windows.
    // Work backwards so a shorter suffix cannot invalidate earlier offsets.
    let size = plan.cuts.len().div_ceil(8);
    for (index, chunk) in plan.cuts.chunks(size).enumerate().rev() {
        let start = if index == 0 {
            0
        } else {
            plan.cuts[index * size - 1]
        };
        let end = *chunk.last().unwrap();

        let mut candidates = [route[..start].to_vec(), route[..start].to_vec()];
        let mut from = start;
        for &to in chunk {
            if to <= from + 2 {
                for trial in &mut candidates {
                    trial.extend_from_slice(&route[from..to]);
                }
            } else {
                let mut inverse: Vec<_> = (0..width).collect();
                for &(a, b) in route[from..to].iter().rev() {
                    inverse.swap(a, b);
                }
                for (parity, trial) in candidates.iter_mut().enumerate() {
                    trial.extend(super::device_word::parallel_restore(path, &inverse, parity));
                }
            }
            from = to;
        }
        for trial in &mut candidates {
            trial.extend_from_slice(&route[end..]);
        }
        for trial in candidates {
            if trial.len() > route.len() || trial == *route {
                continue;
            }
            let mut next = LocalSchedule::new(width, 0);
            let depth = replay_depth(graph, ops, &trial, None, None, Some(&mut next));
            if depth == usize::MAX {
                continue;
            }
            for q in 0..width {
                next.drain(q, usize::MAX);
            }
            let score = depth.min(*next.layers.iter().max().unwrap());
            if score < best {
                best = score;
                *route = trial;
            }
        }
    }
}

// Rank both traversal directions by the complete route cost. A reverse search
// with a closed layout can be replayed backwards from the caller's identity.
#[pyfunction]
pub(super) fn restored_candidates(
    py: Python<'_>,
    width: usize,
    edges: Vec<Edge>,
    wires: Vec<Vec<usize>>,
) -> PyResult<Vec<Vec<Edge>>> {
    if wires.iter().any(|w| {
        !matches!(w.len(), 1 | 2) || w.iter().any(|&q| q >= width) || (w.len() == 2 && w[0] == w[1])
    }) {
        return Err(PyValueError::new_err("invalid routing operand"));
    }
    let graph = checked_graph(width, edges)?;
    py.detach(move || {
        let source = wires;
        let wires: Vec<_> = source.iter().filter(|w| w.len() == 2).cloned().collect();
        let mut best: Vec<Vec<Edge>> = Vec::new();
        for reverse in [false, true] {
            let mut order = wires.clone();
            if reverse {
                order.reverse();
            }
            let limit = best.first().map_or(usize::MAX, Vec::len);
            let mut tied = Vec::new();
            let Some(((_, _, swaps), restore)) =
                route_candidates(&graph, &order, limit, Some(&mut tied))
            else {
                continue;
            };
            if swaps.is_empty() {
                return Ok(vec![swaps]);
            }
            if swaps.len() + restore.len() < limit {
                best.clear();
            }
            for mut candidate in tied {
                if reverse {
                    candidate.reverse();
                }
                if !best.contains(&candidate) {
                    best.push(candidate);
                }
            }
        }
        if let Some(incumbent) = best.first() {
            if width <= 6 && wires.len() <= 64 {
                let pairs = wires.iter().map(|w| (w[0] as u32, w[1] as u32)).collect();
                if let Some(shorter) =
                    super::interaction_search::search(&graph, pairs, incumbent.len() + 1, true)
                        .map_err(PyValueError::new_err)?
                {
                    best.push(
                        shorter
                            .into_iter()
                            .map(|(a, b)| (a as usize, b as usize))
                            .collect(),
                    );
                }
            }
        }
        if let Some(limit) = best.iter().map(Vec::len).min() {
            best.retain(|route| route.len() == limit);
            let refine = (8..=256).contains(&width) && source.len() <= 2048 && limit >= 4;
            if best.len() > 1 || refine || (width <= 16 && limit <= 64 && source.len() <= 256) {
                let mut winner = best
                    .into_iter()
                    .min_by_key(|route| closed_depth(&graph, &source, route))
                    .unwrap();
                if width <= 16 && limit <= 64 && source.len() <= 256 {
                    refine_depth(&graph, &source, &mut winner);
                }
                if refine {
                    refine_restoration(&graph, &source, &mut winner);
                    // A reverse traversal can also expose a replaceable
                    // prefix. Validate the score again in forward order.
                    let reversed: Vec<_> = source.iter().rev().cloned().collect();
                    let mut alternative: Vec<_> = winner.iter().rev().copied().collect();
                    refine_restoration(&graph, &reversed, &mut alternative);
                    alternative.reverse();
                    if alternative != winner
                        && closed_depth(&graph, &source, &alternative)
                            <= closed_depth(&graph, &source, &winner)
                    {
                        winner = alternative;
                    }
                }
                if refine
                    && width >= 16
                    && limit >= width
                    && wires.len() >= width
                    && (limit > 2 * width || wires.len() >= 2 * width)
                {
                    balance_routes(&graph, &source, &wires, &mut winner);
                }
                if refine && width >= 16 {
                    prune_idle(&graph, &source, &mut winner);
                }
                if refine
                    && wires.len() <= 64
                    && width <= 32
                    && limit >= 8
                    && graph.iter().map(Vec::len).sum::<usize>() == 2 * (width - 1)
                {
                    if let Some(center) = graph.iter().position(|row| row.len() == width - 1) {
                        star_routes(&graph, &source, &wires, &mut winner, center);
                    }
                }
                if refine && winner.len() >= width && wires.len() >= width && width >= 8 {
                    let mut base = closed_depth(&graph, &source, &winner);
                    let rev: Vec<_> = source.iter().rev().cloned().collect();
                    for _ in 0..4 {
                        let mut alt = winner.clone();
                        for ops in [&source, &rev] {
                            prune_idle(&graph, ops, &mut alt);
                            refine_restoration(&graph, ops, &mut alt);
                            alt.reverse();
                        }
                        if alt == winner {
                            break;
                        }
                        let d = closed_depth(&graph, &source, &alt);
                        if alt.len() > winner.len() || d > base {
                            break;
                        }
                        winner = alt;
                        base = d;
                    }
                }
                if refine && winner.len() > width * 4 {
                    if let Some(path) = path_order(&graph) {
                        parallel_segments(&graph, &source, &mut winner, &path);
                    }
                }
                return Ok(vec![winner]);
            }
        }
        Ok(best)
    })
}

#[cfg(test)]
mod depth_tests {
    use super::*;

    #[test]
    fn idle_crossings_follow_tokens_across_other_exchanges() {
        let graph = checked_graph(3, vec![(0, 1), (1, 2), (0, 2)]).unwrap();
        let mut route = vec![(0, 1), (1, 2), (0, 2), (1, 2)];
        prune_idle(&graph, &[], &mut route);
        assert_eq!(route, vec![(1, 2), (1, 2)]);
        let path = checked_graph(3, vec![(0, 1), (1, 2)]).unwrap();
        let expected = vec![(0, 1), (0, 1)];
        let mut used = expected.clone();
        prune_idle(&path, &[vec![0, 2]], &mut used);
        assert_eq!(used, expected);
    }

    #[test]
    fn hub_search_handles_a_nonzero_center_and_full_mask() {
        let graph = checked_graph(4, vec![(0, 2), (1, 2), (2, 3)]).unwrap();
        let ops = vec![vec![0, 1]; 64];
        let mut route = vec![(2, 0); 4];
        star_routes(&graph, &ops, &ops, &mut route, 2);
        assert_eq!(route.len(), 2);
        let mut layout = Layout::identity(4);
        for &(a, b) in &route {
            assert!(graph[a].contains(&b));
            layout.swap((a, b));
        }
        assert_eq!(layout.logical, vec![0, 1, 2, 3]);
        assert_eq!(closed_depth(&graph, &ops, &route), 66);
    }

    #[test]
    fn sorted_windows_preserve_a_permuted_path_and_closed_layout() {
        let graph = checked_graph(5, vec![(2, 4), (4, 1), (1, 0), (0, 3)]).unwrap();
        let ops = vec![vec![2], vec![2, 3], vec![2, 1], vec![0, 4]];
        let outward = vec![(2, 4), (4, 1), (1, 0)];
        let mut swaps = outward.clone();
        swaps.extend(outward.iter().rev());
        swaps.extend([(0, 1), (0, 1)]);
        let mut layout = Layout::identity(5);
        let path = path_order(&graph).unwrap();
        parallel_segments(&graph, &ops, &mut swaps, &path);
        assert_ne!(closed_depth(&graph, &ops, &swaps), usize::MAX);
        for edge in swaps {
            assert!(graph[edge.0].contains(&edge.1));
            layout.swap(edge);
        }
        assert_eq!(layout.logical, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn local_gates_break_equal_swap_ties() {
        let graph = checked_graph(3, vec![(0, 1), (1, 2)]).unwrap();
        let ops = vec![vec![0], vec![0], vec![0, 2]];
        // Moving wire 2 overlaps the two local gates on wire 0.
        assert_eq!(closed_depth(&graph, &ops, &[(1, 2), (1, 2)]), 4);
        assert_eq!(closed_depth(&graph, &ops, &[(0, 1), (0, 1)]), 5);
        assert_eq!(closed_depth(&graph, &ops, &[]), usize::MAX);
        let mut path = [(0, 1), (0, 1)];
        refine_depth(&graph, &ops, &mut path);
        assert_eq!(path, [(1, 2), (1, 2)]);
    }
}
