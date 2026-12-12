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

pub(super) fn distances(graph: &[Vec<usize>]) -> Vec<Vec<usize>> {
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

fn restore(layout: &mut Layout, graph: &[Vec<usize>]) -> Vec<Edge> {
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

fn route_serial(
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

fn route_for_device(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    budget: usize,
) -> Option<(sabre::Route, Vec<Edge>)> {
    let distance = distances(graph);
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
    let trials = sabre::trial_routes(graph, wires, 19, 20)?;
    for route in persistent.into_iter().chain(trials) {
        let (_, layout, swaps) = &route;
        let forward = swaps.len();
        let lower = layout_restore::lower_bound(&layout.logical, &distance);
        if forward + lower > budget || (forward + lower, forward) >= best_cost {
            continue;
        }
        let mut restoration = restore_route(layout, graph, swaps);
        if let Some(shorter) =
            layout_restore::shorter_restore(&layout.logical, &edges, &distance, restoration.len())
        {
            restoration = shorter;
        }
        let cost = (forward + restoration.len(), forward);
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
        &graph, &instructions, &matrix_words, routing_budget, use_sabre, project_source_blocks,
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
