//! Emit the packed FlagQuantum device format from scheduled routing events.
//! The Python adapter consumes a byte tag, two little-endian u32s and one f64.
mod scheduling;
pub(super) use scheduling::*;

use super::final_schedule::critical_schedule;
use super::{
    sabre,
    static_pipeline::{checked_graph, Operand},
};
use pyo3::{exceptions::PyValueError, prelude::*};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::sync::{Arc, OnceLock};

pub(super) fn push(word: &mut Vec<u8>, tag: u8, left: usize, right: usize, angle: f64) {
    let mut gate = [0; 17];
    gate[0] = tag;
    gate[1..5].copy_from_slice(&(left as u32).to_le_bytes());
    gate[5..9].copy_from_slice(&(right as u32).to_le_bytes());
    gate[9..].copy_from_slice(&angle.to_le_bytes());
    word.extend_from_slice(&gate);
}

// Translate bound products directly to the existing routing alphabet.
// RXX = CX RX(control) CX. The S conjugations rotate X into Y.
fn expand_products(ops: Vec<Operand>, cz: Option<&mut Vec<usize>>) -> Option<(Vec<Operand>, f64)> {
    expand_tracked(ops, cz, |_, _| {})
}

fn expand_tracked(
    ops: Vec<Operand>,
    mut cz: Option<&mut Vec<usize>>,
    mut record: impl FnMut(Reflection, bool),
) -> Option<(Vec<Operand>, f64)> {
    let mut out = Vec::with_capacity(ops.len());
    let mut phase = 0.;
    let rz = |a, t| ("rz".to_string(), vec![a], vec![t]);
    let single = |name: &str, a| (name.to_string(), vec![a], vec![]);
    let cx = |a, b| ("cx".to_string(), vec![a, b], vec![]);
    for op in ops {
        let start = out.len();
        match (op.0.as_str(), op.1.as_slice(), op.2.as_slice()) {
            ("rxx" | "ryy", &[a, b], &[theta]) if a != b => {
                if op.0 == "ryy" {
                    out.extend([rz(a, -FRAC_PI_2), rz(b, -FRAC_PI_2)]);
                }
                out.extend([cx(a, b), ("rx".to_string(), vec![a], vec![theta]), cx(a, b)]);
                if op.0 == "ryy" {
                    out.extend([rz(a, FRAC_PI_2), rz(b, FRAC_PI_2)]);
                }
                record(
                    Reflection {
                        start,
                        end: out.len(),
                        pair: [a, b],
                    },
                    true,
                );
            }
            ("u3", &[a], &[theta, phi, lambda]) => {
                out.extend([
                    rz(a, lambda),
                    single("sx", a),
                    rz(a, theta - PI),
                    single("sx", a),
                    rz(a, phi - PI),
                ]);
                phase += (phi + lambda) * 0.5 + FRAC_PI_2;
            }
            ("s" | "sdg" | "z", &[a], []) => {
                let t = match op.0.as_str() {
                    "s" => FRAC_PI_2,
                    "sdg" => -FRAC_PI_2,
                    _ => PI,
                };
                out.push(rz(a, t));
                phase += t * 0.5;
            }
            ("y", &[a], []) => out.extend([single("x", a), rz(a, PI)]),
            ("cz", &[a, b], []) => {
                if let Some(positions) = &mut cz {
                    if positions.len() < 8 {
                        positions.push(out.len());
                    }
                }
                out.extend([single("h", b), cx(a, b), single("h", b)]);
                record(
                    Reflection {
                        start,
                        end: out.len(),
                        pair: [a, b],
                    },
                    false,
                );
            }
            ("cy", &[a, b], []) => out.extend([rz(b, -FRAC_PI_2), cx(a, b), rz(b, FRAC_PI_2)]),
            ("cx" | "sx" | "x" | "rx" | "ry" | "rz" | "h", _, _) => out.push(op),
            _ => return None,
        }
    }
    Some((out, phase))
}

type DeviceWord = (Vec<u8>, Vec<usize>, f64);

struct Topology {
    graph: Vec<Vec<usize>>,
    path: Option<Vec<usize>>,
    distance: OnceLock<super::static_pipeline::Distances>,
    window_path: OnceLock<Option<Vec<usize>>>,
}

/// A target owns immutable graph data. Gate dependencies and stochastic
/// search state remain local to the word and its trial order.
#[pyclass(frozen)]
pub(super) struct DeviceTopology(Arc<Topology>);

#[pyfunction]
pub(super) fn prepare_topology(width: usize, edges: Vec<sabre::Edge>) -> PyResult<DeviceTopology> {
    if width == 0 || width > u32::MAX as usize {
        return Err(PyValueError::new_err("invalid device width"));
    }
    let graph = checked_graph(width, edges)?;
    let path = super::static_pipeline::path_order(&graph);
    Ok(DeviceTopology(Arc::new(Topology {
        graph,
        path,
        distance: OnceLock::new(),
        window_path: OnceLock::new(),
    })))
}

fn topology(width: usize, edges: &Bound<'_, PyAny>) -> PyResult<Arc<Topology>> {
    if let Ok(prepared) = edges.cast::<DeviceTopology>() {
        let target = prepared.get();
        if target.0.graph.len() != width {
            return Err(PyValueError::new_err("device topology width mismatch"));
        }
        return Ok(target.0.clone());
    }
    Ok(prepare_topology(width, edges.extract()?)?.0)
}

/// The caller supplies a bidirectional target. Unsupported gates use the
/// general matrix synthesis path for the entire block, never a partial word.
#[pyfunction(signature=(width,edges,operands,seed,trials,closed,cancel=false))]
pub(super) fn compile_sx_cx_word(
    py: Python<'_>,
    width: usize,
    edges: &Bound<'_, PyAny>,
    operands: Vec<Operand>,
    seed: u64,
    trials: usize,
    closed: bool,
    cancel: bool,
) -> PyResult<Option<DeviceWord>> {
    let target = topology(width, edges)?;
    let operands = if cancel {
        if !closed
            || !super::two_qubit_blocks::supported_record(&operands)
            || operands.iter().any(|(_, w, p)| {
                w.iter().any(|&q| q >= width)
                    || (w.len() == 2 && w[0] == w[1])
                    || p.iter().any(|v| !v.is_finite())
            })
        {
            return Ok(None);
        }
        let live = super::local_reduction::direct_indices(width, &operands, true);
        if live.len() == operands.len() {
            return compile_word(py, &target, operands, seed, trials, closed);
        }
        let mut indices = live.into_iter().peekable();
        operands
            .into_iter()
            .enumerate()
            .filter_map(|(i, op)| indices.next_if_eq(&i).map(|_| op))
            .collect()
    } else {
        operands
    };
    compile_word(py, &target, operands, seed, trials, closed)
}

fn compile_word(
    py: Python<'_>,
    target: &Topology,
    operands: Vec<Operand>,
    seed: u64,
    trials: usize,
    closed: bool,
) -> PyResult<Option<DeviceWord>> {
    py.detach(|| compile_native(target, operands, seed, trials, closed))
}

fn compile_native(
    target: &Topology,
    operands: Vec<Operand>,
    seed: u64,
    trials: usize,
    closed: bool,
) -> PyResult<Option<DeviceWord>> {
    let graph = &target.graph;
    let width = graph.len();
    if width == 0 || width > u32::MAX as usize || trials == 0 {
        return Err(PyValueError::new_err("invalid device width or trial count"));
    }
    let (operands, extra_phase) = if closed
        && operands.iter().any(|op| {
            matches!(
                op.0.as_str(),
                "u3" | "rxx" | "ryy" | "s" | "sdg" | "z" | "y" | "cz" | "cy"
            )
        }) {
        if operands
            .iter()
            .any(|op| op.0 == "unitary" || op.2.iter().any(|t| !t.is_finite() || t.abs() > 1e4))
        {
            return Ok(None);
        }
        let Some(expanded) = expand_products(operands, None) else {
            return Ok(None);
        };
        expanded
    } else {
        (operands, 0.)
    };
    let Some(wires) = checked_wires(width, &operands)? else {
        return Ok(None);
    };
    route_word(target, &operands, &wires, seed, trials, closed, extra_phase).map(Some)
}

fn checked_wires(width: usize, operands: &[Operand]) -> PyResult<Option<Vec<Vec<usize>>>> {
    let mut wires = Vec::with_capacity(operands.len());
    for (name, slots, angles) in operands {
        match (name.as_str(), slots.as_slice(), angles.as_slice()) {
            ("h" | "x" | "sx", [_], []) => (),
            ("cx", [a, b], []) if a != b => (),
            ("ry" | "rx" | "rz", [_], [theta]) if theta.is_finite() => (),
            _ => return Ok(None),
        }
        if slots.iter().any(|&slot| slot >= width) {
            return Err(PyValueError::new_err("invalid device operand"));
        }
        wires.push(slots.clone());
    }
    Ok(Some(wires))
}

// CZ(a,b) expands to H(b), CX(a,b), H(b). Only those three placements
// change. Keep the routing input and the block reducer's operands in sync.
fn flip_cz(ops: &mut [Operand], wires: &mut [Vec<usize>], i: usize) {
    ops[i + 1].1.swap(0, 1);
    let target = ops[i + 1].1[1];
    ops[i].1[0] = target;
    ops[i + 2].1[0] = target;
    for j in i..i + 3 {
        wires[j].copy_from_slice(&ops[j].1);
    }
}

/// Reuse the expansion, never the schedule. Preserve Python's tie order:
/// each single reversal in source order, then the original circuit.
#[pyfunction]
pub(super) fn cz_routes(
    py: Python<'_>,
    target: &DeviceTopology,
    operands: Vec<Operand>,
    seed: u64,
) -> PyResult<Vec<DeviceWord>> {
    if operands
        .iter()
        .any(|op| op.2.iter().any(|t| !t.is_finite() || t.abs() > 1e4))
    {
        return Ok(Vec::new());
    }
    let mut positions = Vec::new();
    let Some((mut ops, phase)) = expand_products(operands, Some(&mut positions)) else {
        return Ok(Vec::new());
    };
    let Some(mut wires) = checked_wires(target.0.graph.len(), &ops)? else {
        return Ok(Vec::new());
    };
    py.detach(|| {
        let mut routes = Vec::with_capacity(positions.len() + 1);
        for i in positions {
            flip_cz(&mut ops, &mut wires, i);
            routes.push(route_word(&target.0, &ops, &wires, seed, 8, true, phase)?);
            flip_cz(&mut ops, &mut wires, i);
        }
        routes.push(route_word(&target.0, &ops, &wires, seed, 8, true, phase)?);
        Ok(routes)
    })
}

fn route_word(
    target: &Topology,
    operands: &[Operand],
    wires: &[Vec<usize>],
    seed: u64,
    trials: usize,
    closed: bool,
    extra_phase: f64,
) -> PyResult<DeviceWord> {
    let graph = &target.graph;
    let width = graph.len();

    let disconnected = || PyValueError::new_err("interaction spans disconnected components");
    if closed {
        let mut choices = Vec::new();
        closed_route(target, wires, operands, seed, trials, &mut choices)
            .ok_or_else(disconnected)?;
        // Score both source orders after device lowering. Rewriting a
        // remote interaction changes the available SWAP cancellations.
        if operands.iter().all(|op| {
            op.0 != "sx"
                && op
                    .2
                    .iter()
                    .all(|a| a.abs() < 1e4 && (a.abs() > 1e-11 || *a == 0.))
        }) {
            let blocks = super::two_qubit_blocks::Members::collect(width, operands).0;
            if let Some(short) = super::standard_blocks::reduce_windows(operands, &blocks) {
                let order: Vec<_> = short.iter().map(|op| op.1.clone()).collect();
                closed_route(target, &order, &short, seed, trials, &mut choices)
                    .ok_or_else(disconnected)?;
            }
        }
        return finish_choices(target, choices, extra_phase);
    }
    let (events, layout, _) = sabre::route(graph, wires, seed, trials).ok_or_else(disconnected)?;
    let (word, phase) = lower(&events, operands);
    Ok((word, layout.physical, phase))
}

/// Score a closed route only after pulse folding and scalar accounting.
fn finish_choices(
    target: &Topology,
    choices: Vec<Choice>,
    extra_phase: f64,
) -> PyResult<DeviceWord> {
    let width = target.graph.len();
    let disconnected = || PyValueError::new_err("interaction spans disconnected components");
    let (mut best, word, phase) = choices
        .into_iter()
        .map(|(mut best, mut word, phase)| {
            for reverse in [false, true] {
                let mut shifted = shift_z(&word, width, reverse);
                if shifted == word {
                    continue;
                }
                cancel_cx(&mut shifted, width);
                let score = cost(&shifted, width);
                if score < best || (score == best && shifted.len() < word.len()) {
                    word = shifted;
                    best = score;
                }
            }
            if let Some(path) = &target.path {
                if let Some(linear) = linear_windows(&word, path) {
                    let key = cost(&linear, width);
                    if key < best {
                        word = linear;
                        best = key;
                    }
                }
            }
            (best, word, phase)
        })
        .min_by_key(|(key, w, _)| (*key, w.len()))
        .ok_or_else(disconnected)?;
    let mut result = word;
    let mut correction = 0.;
    for _ in 0..2 {
        let previous = (best, result.len());
        for reverse in [false, true] {
            let current = correction;
            let (framed, angle) = propagate_paulis(&result, width, reverse);
            let shifted = shift_x(&result, width, reverse);
            // Both scans would generate the same two candidates. A tie
            // keeps the first phase, even if the corrections differ.
            let duplicate = framed == shifted;
            for (input, delta) in [(framed, angle), (shifted, 0.)]
                .into_iter()
                .take(if duplicate { 1 } else { 2 })
            {
                for direction in [false, true] {
                    let mut candidate = shift_z(&input, width, direction);
                    // The incumbent has already had adjacent CXs
                    // cancelled. Equal bytes cannot strictly improve it.
                    if candidate == result {
                        continue;
                    }
                    cancel_cx(&mut candidate, width);
                    let score = cost(&candidate, width);
                    if score.1 <= best.1
                        && score.2 <= best.2
                        && (score, candidate.len()) < (best, result.len())
                    {
                        result = candidate;
                        best = score;
                        correction = current + delta;
                    }
                }
            }
        }
        if (best, result.len()) == previous {
            break;
        }
    }
    let (mut compact, adjustment) = fold_pulses(&result, width);
    cancel_cx(&mut compact, width);
    if compact.len() < result.len() {
        result = compact;
        correction += adjustment;
    }
    Ok((
        result,
        (0..width).collect(),
        phase + correction + extra_phase,
    ))
}

/// Evaluate a bidirectionally refined placement as a separate closed
/// candidate. Never reuse the inverse of the body SWAPs for a nonidentity
/// starting layout: that would restore the start rather than logical order.
#[pyfunction]
pub(super) fn layout_word(
    py: Python<'_>,
    target: &DeviceTopology,
    mut operands: Vec<Operand>,
    seed: u64,
    incumbent_cx: usize,
) -> PyResult<Option<DeviceWord>> {
    let target = &target.0;
    let width = target.graph.len();
    if !(4..=8).contains(&width) || operands.len() > 256 {
        return Ok(None);
    }
    let mut scalar = 0.;
    let mut logical = 0;
    for (name, wires, params) in &mut operands {
        if params
            .iter()
            .any(|t| !t.is_finite() || t.abs() >= 1e4 || (*t != 0. && t.abs() <= 1e-11))
            || wires.iter().any(|&q| q >= width)
        {
            return Ok(None);
        }
        if name == "phase" && params.len() == 1 {
            scalar += params[0] * 0.5;
            *name = "rz".into();
        }
        if wires.len() == 2 {
            logical += if matches!(name.as_str(), "rxx" | "ryy") {
                2
            } else {
                1
            };
        }
    }
    if logical == 0
        || incumbent_cx < logical + 6
        || !super::two_qubit_blocks::supported_record(&operands)
    {
        return Ok(None);
    }
    let Some((ops, phase)) = expand_products(operands, None) else {
        return Ok(None);
    };
    let Some(wires) = checked_wires(width, &ops)? else {
        return Ok(None);
    };
    py.detach(|| {
        let Some(routes) = sabre::layout_trials(&target.graph, &wires, seed, 3) else {
            return Ok(None);
        };
        let restore = |mut layout: super::static_pipeline::Layout| {
            if let Some(path) = &target.path {
                parallel_restore(path, &layout.logical, 0)
            } else {
                super::static_pipeline::restore(&mut layout, &target.graph)
            }
        };
        let mut choices = Vec::new();
        for (initial, (body, end, _)) in routes {
            let entry = restore(initial);
            let exit = restore(end);
            let swap = |(a, b)| (None, vec![a, b]);
            let mut events: Vec<_> = entry
                .into_iter()
                .rev()
                .map(swap)
                .chain(body)
                .chain(exit.into_iter().map(swap))
                .collect();
            orient_swaps(&mut events, &ops, width);
            let (mut word, angle) = lower(&events, &ops);
            cancel_cx(&mut word, width);
            retain(&mut choices, word, angle, width);
        }
        // Budget the expensive pulse passes by the excess CX after
        // adjacent cancellations. Paths get extra slack for linear_windows.
        // This is a search heuristic, not a bound on possible savings.
        let slack = if target.path.is_some() {
            2 * width
        } else {
            width
        };
        if choices
            .iter()
            .all(|(score, _, _)| score.1 > incumbent_cx.saturating_add(slack))
        {
            return Ok(None);
        }
        finish_choices(target, choices, phase + scalar).map(Some)
    })
}

// Adapted from Qiskit 2.6.2, crates/transpiler/src/passes/vf2/vf2_layout.rs.
// (C) Copyright IBM 2022. Licensed under Apache-2.0.
// See tools/reference/native_pipeline/vendor/qiskit/LICENSE.txt.
// Modified for unweighted symmetric graphs. The frontier search is local:
// prefer nearby placements because both layout boundaries must be restored.
fn embedded_layout(
    graph: &[Vec<usize>],
    wires: &[Vec<usize>],
    distances: &[Vec<usize>],
) -> Option<super::static_pipeline::Layout> {
    use super::static_pipeline::Layout;
    let n = graph.len();
    let mut neighbors = [0u16; 8];
    for w in wires {
        if let &[a, b] = w.as_slice() {
            neighbors[a] |= 1 << b;
            neighbors[b] |= 1 << a;
        }
    }
    let mut available = [0u16; 8];
    for (a, row) in graph.iter().enumerate() {
        for &b in row {
            available[a] |= 1 << b;
        }
    }
    if neighbors.iter().map(|x| x.count_ones()).sum::<u32>()
        > available.iter().map(|x| x.count_ones()).sum::<u32>()
    {
        return None;
    }
    // The matcher only reads these two adjacency masks and the distances
    // derived from the physical graph. Reflection changes the ordered
    // operands but preserves the interaction mask. Keep the last two
    // problems so a reduced variant does not displace the original.
    type Key = (usize, [u16; 8], [u16; 8]);
    type Entry = (Key, Option<Layout>);
    thread_local! {
        static RECENT: std::cell::RefCell<[Option<Entry>; 2]> =
            const { std::cell::RefCell::new([None, None]) };
    }
    let key = (n, available, neighbors);
    if let Some(found) = RECENT.with_borrow(|recent| {
        recent
            .iter()
            .flatten()
            .find(|(k, _)| *k == key)
            .map(|(_, layout)| layout.clone())
    }) {
        return found;
    }
    struct Matcher<'a> {
        neighbors: [u16; 8],
        available: [u16; 8],
        distances: &'a [Vec<usize>],
        best: Option<Layout>,
        bound: usize,
        remaining: usize,
    }
    impl Matcher<'_> {
        fn extend(&mut self, layout: &mut Layout, mapped: u16, free: u16, cost: usize) {
            if cost >= self.bound || self.remaining == 0 {
                return;
            }
            self.remaining -= 1;
            if free == 0 {
                self.bound = cost;
                self.best = Some(layout.clone());
                return;
            }
            let q = (0..layout.physical.len())
                .filter(|&q| mapped & (1 << q) == 0)
                .max_by_key(|&q| {
                    (
                        (self.neighbors[q] & mapped).count_ones(),
                        self.neighbors[q].count_ones(),
                    )
                })
                .unwrap();
            let mut candidates = free;
            let mut required = self.neighbors[q] & mapped;
            while required != 0 {
                let p = required.trailing_zeros() as usize;
                candidates &= self.available[layout.physical[p]];
                required &= required - 1;
            }
            let needed = (self.neighbors[q] & !mapped).count_ones();
            while candidates != 0 {
                let slot = if candidates & (1 << q) != 0 {
                    q
                } else {
                    candidates.trailing_zeros() as usize
                };
                candidates &= !(1 << slot);
                if (self.available[slot] & free).count_ones() < needed {
                    continue;
                }
                layout.physical[q] = slot;
                layout.logical[slot] = q;
                self.extend(
                    layout,
                    mapped | (1 << q),
                    free & !(1 << slot),
                    cost + self.distances[q][slot],
                );
            }
        }
    }
    let mut search = Matcher {
        neighbors,
        available,
        distances,
        best: None,
        bound: usize::MAX,
        remaining: 512,
    };
    search.extend(&mut Layout::identity(n), 0, (1 << n) - 1, 0);
    RECENT.with_borrow_mut(|recent| {
        recent[1] = recent[0].take();
        recent[0] = Some((key, search.best.clone()));
    });
    search.best
}

/// Transpose the logical circuit, not its adjoint. The device alphabet
/// is symmetric, so transposing the routed output only reverses its order.
/// The sign from Y^T = -Y must be restored even for exact-state callers.
fn transpose_operands(ops: &mut [Operand]) -> Option<f64> {
    let mut odd = false;
    for (name, _, params) in ops.iter_mut() {
        match (name.as_str(), params.as_mut_slice()) {
            ("x" | "h" | "z" | "s" | "sdg" | "sx" | "t" | "tdg" | "cx" | "cz", []) => (),
            ("rx" | "rz" | "phase" | "rxx" | "ryy" | "rzz", [_]) => (),
            ("y", []) => odd = !odd,
            ("ry", [theta]) => *theta = -*theta,
            ("u3", [theta, phi, lambda]) => {
                *theta = -*theta;
                std::mem::swap(phi, lambda);
            }
            _ => return None,
        }
    }
    ops.reverse();
    Some(if odd { PI } else { 0. })
}

const TRANSPOSE_LIMIT: usize = 32;

/// Keep the full search for short CX sequences. For longer sequences
/// require at least one third idle slots (each CX occupies two slots).
/// This limits search cost and does not bound the possible improvement.
fn transpose_budget(width: usize, (cx, depth, size): Score) -> bool {
    depth != 0 && (cx < TRANSPOSE_LIMIT || 3 * (size + cx) <= 2 * width * depth)
}

// A mixed RXX/RYY pair counts in either direction. Keep singleton
// products and directed interactions exactly as supplied.
fn reversed_products(ops: &[Operand]) -> Option<Vec<Operand>> {
    let bit = |op: &Operand| match (op.0.as_str(), op.1.as_slice()) {
        ("rxx" | "ryy", &[a, b]) if a < 8 && b < 8 => 1u64 << (8 * a.min(b) + a.max(b)),
        _ => 0,
    };
    let (mut seen, mut repeated) = (0, 0);
    for op in ops {
        let mask = bit(op);
        repeated |= seen & mask;
        seen |= mask;
    }
    if repeated == 0 {
        return None;
    }
    let mut alternate = ops.to_vec();
    for op in &mut alternate {
        if repeated & bit(op) != 0 {
            op.1.reverse();
        }
    }
    Some(alternate)
}

// The exact path and the alternative product order do not depend on
// consolidation. Keep selection in the adapter, in the original order.
#[pyfunction(signature = (target, seed, ops, alternate=None))]
pub(super) fn chain_routes(
    py: Python<'_>,
    target: &DeviceTopology,
    seed: u64,
    ops: Vec<Operand>,
    alternate: Option<Vec<Operand>>,
) -> PyResult<(
    Vec<(DeviceWord, Vec<f64>)>,
    Option<DeviceWord>,
    Option<DeviceWord>,
)> {
    // Consolidation normalizes phase to RZ with a scalar correction.
    // The exact path requires expand_tracked's source alphabet instead.
    if target.0.path.is_none() || ops.iter().any(|op| op.0 == "phase") {
        return Ok((consolidated_routes(py, target, seed, ops)?, None, None));
    }
    let alternate = alternate.or_else(|| reversed_products(&ops));
    let Some(alternate) = alternate else {
        let candidates = consolidated_routes(py, target, seed, ops.clone())?;
        return Ok((candidates, py.detach(|| exact_path(&target.0, ops))?, None));
    };
    let input = ops.clone();
    let path = || -> PyResult<_> {
        let exact = exact_path(&target.0, input)?;
        let other = if exact.is_some() {
            compile_native(&target.0, alternate, seed, 8, true)?
        } else {
            None
        };
        Ok((exact, other))
    };
    let (routes, candidates) = overlap(path, || consolidated_routes(py, target, seed, ops));
    let (exact, other) = routes?;
    Ok((candidates?, exact, other))
}

#[pyfunction]
pub(super) fn placement_pair(
    py: Python<'_>,
    target: &DeviceTopology,
    ops: Vec<Operand>,
    seed: u64,
    bound: Score,
) -> PyResult<(Option<DeviceWord>, Option<(Vec<u8>, f64)>)> {
    let search =
        |ops| placement_search(target, ops, seed, bound.0, Some((bound.1, bound.2)), false);
    let reverse = || -> PyResult<_> {
        let mut transposed = ops.clone();
        let Some(sign) = transpose_operands(&mut transposed) else {
            return Ok(None);
        };
        let Some((mut word, layout, phase)) = search(transposed)? else {
            return Ok(None);
        };
        if !layout.iter().copied().eq(0..target.0.graph.len()) {
            return Ok(None);
        }
        reverse_gates(&mut word);
        Ok(Some((word, phase + sign)))
    };
    let (back, forward) = py.detach(|| overlap(reverse, || search(ops.clone())));
    Ok((forward?, back?))
}

#[pyfunction(signature=(target,ops,seed,bound,baseline,rejected=None,prepared=None))]
pub(super) fn retry_restored(
    py: Python<'_>,
    target: &DeviceTopology,
    mut ops: Vec<Operand>,
    seed: u64,
    bound: (usize, usize, usize),
    baseline: (&[u8], bool),
    rejected: Option<(&[u8], f64)>,
    prepared: Option<(&[u8], f64)>,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use super::final_schedule::{bidirectional_schedule, emitted_cost};
    let width = target.0.graph.len();
    let Some(mut best) = emitted_cost(baseline.0, width, baseline.1) else {
        return Ok(None);
    };
    let mut winner = None;
    let mut consider = |word: &[u8], phase: f64, best: &mut Score| -> PyResult<()> {
        if !phase.is_finite() || word.len() > 512 * 17 {
            return Ok(());
        }
        let repair = phase % std::f64::consts::TAU != 0.;
        let scheduled = bidirectional_schedule(word, width, repair)?;
        let candidate = scheduled.as_deref().unwrap_or(word);
        if let Some(key) = emitted_cost(candidate, width, repair) {
            if key < *best && key.1 <= best.1 && key.2 <= best.2 {
                *best = key;
                winner = Some((candidate.to_vec(), phase));
            }
        }
        Ok(())
    };
    if let Some((gates, phase)) = rejected {
        consider(gates, phase, &mut best)?;
    }
    if target.0.path.is_some()
        && ops.len() <= TRANSPOSE_LIMIT
        && (rejected.is_none() || (width <= 4 && transpose_budget(width, best)))
    {
        if let Some((word, scalar)) = prepared {
            consider(word, scalar, &mut best)?;
        } else if let Some(sign) = transpose_operands(&mut ops) {
            if let Some((mut gates, layout, phase)) =
                restored_placement(py, target, ops, seed, bound.0, Some((bound.1, bound.2)))?
            {
                if layout.iter().copied().eq(0..width) {
                    reverse_gates(&mut gates);
                    consider(&gates, phase + sign, &mut best)?;
                }
            }
        }
    }
    Ok(winner)
}

// Symmetric interactions have the same matrix in either operand order,
// but their directed expansions can select different SWAPs and cancellations.
fn reflect_interactions(ops: &mut [Operand], cx: usize, overhead: usize) -> bool {
    let mut symmetric = 0;
    let mut logical = 0;
    for (name, wires, _) in ops {
        if wires.len() != 2 {
            continue;
        }
        logical += 1;
        if matches!(name.as_str(), "cz" | "rxx" | "ryy") {
            logical += usize::from(name != "cz");
            symmetric += 1;
            wires.swap(0, 1);
        }
    }
    // A search budget, not a lower bound on the achievable CX count.
    symmetric >= 2 && cx >= logical + overhead
}

/// A bounded set of single reversals. The ends influence the initial
/// layout and restoration, while CZ can change CX cancellation inside a run.
fn reversal_sites(ops: &[Operand], cx: usize, width: usize) -> Vec<usize> {
    let mut logical = 0;
    let mut sites = Vec::new();
    let mut cz_count = 0;
    let mut last_cz = None;
    for (i, (name, wires, _)) in ops.iter().enumerate() {
        if wires.len() != 2 {
            continue;
        }
        logical += 1;
        match name.as_str() {
            "cz" => {
                last_cz = Some(i);
                cz_count += 1;
            }
            "rxx" | "ryy" => logical += 1,
            _ => continue,
        }
        sites.push(i);
    }
    // Bound repeated routing work more tightly on wider devices.
    let budget = if width == 4 { 12 } else { 8 };
    if sites.len() < 2 || logical > budget || cx < logical + 3 {
        return Vec::new();
    }
    let middle = last_cz.unwrap_or(sites[sites.len() / 2]);
    let mut selected = vec![sites[0], *sites.last().unwrap()];
    if !selected.contains(&middle) {
        selected.push(middle);
    }
    // Append only after the existing candidates, so a new trial must
    // dominate the previous winner on every emitted metric.
    if width == 4 && cx <= 5 * width && sites.len() >= 5 && cz_count >= 3 {
        if let Some(&i) = sites
            .iter()
            .filter(|&&i| ops[i].0 == "cz")
            .nth(cz_count / 2)
        {
            if !selected.contains(&i) {
                selected.push(i);
            }
        }
    }
    selected
}

// Pick one alternative orientation without enumerating 2^n masks.
// A chain benefits from alternating the direction of successive
// interactions. On a branching graph, vary both ends of the route.
// If symmetric gates dominate, move the first change to the middle
// to keep the initial placement stable.
fn orient_subset(ops: &mut [Operand], line: bool) -> bool {
    let symmetric = |op: &Operand| matches!(op.0.as_str(), "cz" | "rxx" | "ryy");
    let count = ops.iter().filter(|op| symmetric(op)).count();
    if count < 6 {
        return false;
    }
    let majority = 2 * count > ops.iter().filter(|op| op.1.len() == 2).count();
    for (i, op) in ops.iter_mut().filter(|op| symmetric(op)).enumerate() {
        let flip = if line {
            i % 2 == 0
        } else if majority {
            i == count / 2 - 1 || i == count / 2 || i + 1 == count
        } else {
            i == 0 || i + 1 == count
        };
        if flip {
            op.1.swap(0, 1);
        }
    }
    true
}

// Select one orientation for a second physical synthesis pass. On
// chains leave the endpoints stable, on rings distribute reflections
// among symmetric interactions, and on complete graphs change the
// final block without changing the order of the directed gates.
fn orient_for_synthesis(ops: &mut [Operand], line: bool, complete: bool) -> bool {
    let symmetric = |op: &Operand| matches!(op.0.as_str(), "cz" | "rxx" | "ryy");
    let count = ops.iter().filter(|op| symmetric(op)).count();
    let total = ops.iter().filter(|op| op.1.len() == 2).count();
    if count < 4 || count * 2 < total {
        return false;
    }
    for (i, op) in ops.iter_mut().filter(|op| symmetric(op)).enumerate() {
        let flip = if line {
            i == count / 2 - 1 || i == count / 2 || i + 2 == count
        } else if complete {
            count == total || i + 2 >= count
        } else if count == total {
            i % 2 == 1
        } else if count * 2 == total {
            i == 0 || i + 1 == count
        } else {
            i >= count / 2
        };
        if flip {
            op.1.swap(0, 1);
        }
    }
    true
}

// Traverse the transposed word. Flipping a CX requires a basis change
// on both wires on each side. The other accepted interactions are symmetric.
fn transpose_interactions(
    mut ops: Vec<Operand>,
    line: bool,
    complete: bool,
) -> Option<(Vec<Operand>, f64)> {
    let mut phase = transpose_operands(&mut ops)?;
    let count = ops.iter().filter(|op| op.1.len() == 2).count();
    let mut out = Vec::with_capacity(ops.len() + 8);
    let mut index = 0;
    let mut directed = 0;
    for (mut name, mut wires, params) in ops {
        if name == "phase" {
            phase += params[0] * 0.5;
            name = "rz".into();
        }
        if wires.len() == 2 {
            if !matches!(name.as_str(), "cx" | "cz" | "rxx" | "ryy") {
                return None;
            }
            directed += usize::from(name == "cx");
            let flip = if complete {
                (name == "cx" && directed == 2) || (count >= 8 && index + 3 == count)
            } else if line {
                index + 2 != count
            } else {
                index == count / 2 || index + 1 == count
            };
            index += 1;
            if flip {
                if name == "cx" {
                    append_reversed_cx(&mut out, wires[0], wires[1]);
                    continue;
                }
                wires.swap(0, 1);
            }
        }
        out.push((name, wires, params));
    }
    Some((out, phase))
}

// Restrict relabeling to a repeated opening interaction. In this
// situation a different tie break can move both meetings together.
fn relabel_trial(target: &Topology, ops: &[Operand], best: Score) -> Option<[usize; 4]> {
    if target.graph.len() != 4 || ops.len() > 32 || !(10..24).contains(&best.0) {
        return None;
    }
    let mut pairs = ops.iter().filter(|op| op.1.len() == 2);
    let first = pairs.next()?;
    let second = pairs.next()?;
    let (a, b) = (first.1[0], first.1[1]);
    if a >= 4 || b >= 4 || a == b || !second.1.contains(&a) || !second.1.contains(&b) {
        return None;
    }
    let count = pairs.count() + 2;
    let mut order = [0, 1, 2, 3];
    if let Some(path) = &target.path {
        if first.0 != "cx" || second.0 != "cx" || count < 4 || best.0 < 2 * count {
            return None;
        }
        order.swap(path[0], path[1]);
    } else if target.graph.iter().all(|row| row.len() == 2) && !target.graph[a].contains(&b) {
        // Put the opening pair first. On short words give its second
        // operand the lower rank; otherwise visit unused sites in reverse.
        let mut rest = (0..4).filter(|&q| q != a && q != b);
        let (c, d) = (rest.next()?, rest.next()?);
        let sites = if count <= 4 {
            [b, a, c, d]
        } else {
            [a, b, d, c]
        };
        for (rank, site) in sites.into_iter().enumerate() {
            order[site] = rank;
        }
    } else {
        return None;
    }
    Some(order)
}

fn append_reversed_cx(out: &mut Vec<Operand>, a: usize, b: usize) {
    let basis = [a, b].map(|q| ("h".to_owned(), vec![q], vec![]));
    out.extend(basis.clone());
    out.push(("cx".to_owned(), vec![b, a], vec![]));
    out.extend(basis);
}

// Try just one physical change of basis, on a repeated directed CX.
fn change_repeated_pair(gates: &[u8], line: bool) -> Option<Vec<Operand>> {
    let mut pairs = gates
        .chunks_exact(17)
        .enumerate()
        .filter(|(_, g)| g[0] == b'C');
    let mut prev = pairs.next()?;
    let site = pairs.find_map(|(i, g)| {
        let same = prev.1[1..9] == g[1..9];
        let pos = if line { prev.0 } else { i };
        prev = (i, g);
        same.then_some(pos)
    })?;
    let mut ops = Vec::with_capacity(gates.len() / 17 + 4);
    for (i, g) in gates.chunks_exact(17).enumerate() {
        let (a, b) = (g[1] as usize, g[5] as usize);
        match g[0] {
            b'C' if i == site => append_reversed_cx(&mut ops, a, b),
            b'C' => ops.push(("cx".into(), vec![a, b], vec![])),
            b'S' => ops.push(("sx".into(), vec![a], vec![])),
            b'X' => ops.push(("x".into(), vec![a], vec![])),
            b'Z' => ops.push((
                "rz".into(),
                vec![a],
                vec![f64::from_le_bytes(g[9..].try_into().ok()?)],
            )),
            _ => return None,
        }
    }
    Some(ops)
}

fn relabeled_route(
    py: Python<'_>,
    target: &DeviceTopology,
    ops: Vec<Operand>,
    rank: [usize; 4],
    seed: u64,
    bound: Score,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    let candidate = py.detach(|| mapped_candidate(target, ops, rank, seed))?;
    finish_mapped(py, target, candidate, seed, bound, None)
}

fn mapped_candidate(
    target: &DeviceTopology,
    ops: Vec<Operand>,
    rank: [usize; 4],
    seed: u64,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    if !super::two_qubit_blocks::supported_record(&ops)
        || ops.iter().any(|(_, w, p)| {
            w.iter().any(|&q| q >= 4)
                || (w.len() == 2 && w[0] == w[1])
                || p.iter().any(|v| !v.is_finite())
        })
    {
        return Ok(None);
    }
    let line = target.0.path.is_some();
    let count = ops.iter().filter(|op| op.1.len() == 2).count();
    let symmetric = ops
        .iter()
        .filter(|op| op.1.len() == 2 && op.0 != "cx")
        .count();
    let mut candidate = Vec::with_capacity(ops.len());
    let (mut pair, mut sym) = (0, 0);
    for (name, mut wires, params) in ops {
        for q in &mut wires {
            *q = rank[*q];
        }
        if wires.len() == 2 {
            if name == "cy" {
                return Ok(None);
            }
            pair += 1;
            sym += usize::from(name != "cx");
            let flip = if line {
                pair % 4 == 0
            } else if count <= 4 {
                pair == 2
            } else {
                name != "cx" && (sym <= 2 || sym == symmetric)
            };
            if flip {
                if name == "cx" {
                    append_reversed_cx(&mut candidate, wires[0], wires[1]);
                    continue;
                }
                wires.swap(0, 1);
            }
        }
        candidate.push((name, wires, params));
    }
    let mut edges = Vec::new();
    let mut inverse = [0u8; 4];
    for (a, row) in target.0.graph.iter().enumerate() {
        inverse[rank[a]] = a as u8;
        for &b in row {
            if a < b {
                edges.push((rank[a], rank[b]));
            }
        }
    }
    let mapped = prepare_topology(4, edges)?;
    retain_direct(4, &mut candidate);
    let route = compile_native(&mapped.0, candidate, seed, 1, true)?;
    let Some((mut gates, phase)) = schedule_retry(&mapped, route, 0., false, true)? else {
        return Ok(None);
    };
    // Return to real labels before selecting the phase site or scoring.
    for g in gates.chunks_exact_mut(17) {
        g[1] = inverse[g[1] as usize];
        if g[0] == b'C' {
            g[5] = inverse[g[5] as usize];
        }
    }
    Ok(Some((gates, phase)))
}

fn finish_mapped(
    py: Python<'_>,
    target: &DeviceTopology,
    candidate: Option<(Vec<u8>, f64)>,
    seed: u64,
    bound: Score,
    prepared: Option<PyResult<Option<(Vec<u8>, f64)>>>,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use super::final_schedule::emitted_cost;
    let Some((gates, phase)) = candidate else {
        return Ok(None);
    };
    let repair = phase % std::f64::consts::TAU != 0.;
    let Some(score) = emitted_cost(&gates, 4, repair) else {
        return Ok(None);
    };
    if dominates(score, bound) {
        return Ok(Some((gates, phase)));
    }
    if score.0 >= bound.0 || gates.len() > 96 * 17 {
        return Ok(None);
    }
    let correction = match prepared {
        Some(result) => result?,
        None => py.detach(|| correct_pair(target, &gates, phase, seed))?,
    };
    Ok(correction.filter(|(word, angle)| {
        let repair = angle % std::f64::consts::TAU != 0.;
        emitted_cost(word, 4, repair).is_some_and(|score| dominates(score, bound))
    }))
}

fn correct_pair(
    target: &DeviceTopology,
    gates: &[u8],
    phase: f64,
    seed: u64,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    let line = target.0.path.is_some();
    let Some(mut ops) = change_repeated_pair(gates, line) else {
        return Ok(None);
    };
    retain_direct(4, &mut ops);
    let Some((mut word, layout, delta)) = compile_native(&target.0, ops, seed, 1, true)? else {
        return Ok(None);
    };
    let scalar = delta + phase;
    let extra = if scalar % std::f64::consts::TAU != 0. {
        2
    } else {
        0
    };
    if let Some(short) = compact_schedule(target, &word, extra)? {
        word = short;
    }
    if let Some(short) = compact_swaps(target, &word, extra)? {
        word = short;
    }
    schedule_retry(target, Some((word, layout, scalar)), 0., false, true)
}

fn dominates(score: Score, bound: Score) -> bool {
    score < bound && score.1 <= bound.1 && score.2 <= bound.2
}

// Retry from logical operands only after all physical rewrites. A
// candidate must beat the emitted incumbent, including the phase tail.
#[pyfunction]
pub(super) fn retry_closed_route(
    py: Python<'_>,
    target: &DeviceTopology,
    ops: Vec<Operand>,
    seed: u64,
    baseline: (&[u8], bool),
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use super::final_schedule::emitted_cost;
    let width = target.0.graph.len();
    if !(4..=6).contains(&width) || ops.len() > 64 || baseline.0.len() > 512 * 17 {
        return Ok(None);
    }
    let Some(best) = emitted_cost(baseline.0, width, baseline.1) else {
        return Ok(None);
    };

    let complete = width == 4 && target.0.graph.iter().all(|row| row.len() == width - 1);
    let line = target.0.path.is_some();
    // Restrict the extra trial to small complete devices with idle slots
    // or sparse six-wire routes with substantial exchange overhead.
    let selected = ops.len() <= 24
        && ((complete && (4..=12).contains(&best.0) && best.1 >= 2 * best.0)
            || (width == 6
                && best.0 >= 4 * width
                && best.0 < width * (width + 2)
                && (line || target.0.graph.iter().all(|row| row.len() == 2))));
    let rank = relabel_trial(&target.0, &ops, best);
    let trial = if rank.is_some() {
        Some(ops.clone())
    } else if selected {
        let pairs = ops.iter().filter(|op| op.1.len() == 2).count();
        let directed = ops.iter().filter(|op| op.0 == "cx").count();
        let eligible = if complete {
            directed >= 2 && pairs >= 4
        } else if line {
            directed == 1 && pairs <= width
        } else {
            directed >= 3 && pairs >= width && best.0 >= 3 * pairs
        };
        eligible.then(|| ops.clone())
    } else {
        None
    };
    let incumbent = retry_original(py, target, ops, seed, best)?;
    let Some(input) = trial else {
        return Ok(incumbent);
    };
    // Compare against the old retry's winner, including its phase tail.
    let bound = match &incumbent {
        Some((word, scalar)) => {
            let repair = scalar % std::f64::consts::TAU != 0.;
            let Some(score) = emitted_cost(word, width, repair) else {
                return Ok(incumbent);
            };
            score
        }
        None => best,
    };
    if let Some(order) = rank {
        return Ok(relabeled_route(py, target, input, order, seed, bound)?.or(incumbent));
    }
    let Some((mut candidate, sign)) = transpose_interactions(input, line, complete) else {
        return Ok(incumbent);
    };
    if !super::two_qubit_blocks::supported_record(&candidate)
        || candidate.iter().any(|(_, w, p)| {
            w.iter().any(|&q| q >= width)
                || (w.len() == 2 && w[0] == w[1])
                || p.iter().any(|t| !t.is_finite())
        })
    {
        return Ok(incumbent);
    }
    retain_direct(width, &mut candidate);
    let route = compile_word(py, &target.0, candidate, seed, 1, true)?;
    Ok(finish_retry(target, route, sign, true, true, bound)?.or(incumbent))
}

fn retry_original(
    py: Python<'_>,
    target: &DeviceTopology,
    mut ops: Vec<Operand>,
    seed: u64,
    best: Score,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    let width = target.0.graph.len();
    let line = target.0.path.is_some();
    let short = width == 4 && ops.len() <= 16 && best.0 <= 3 * width && best.1 >= 2 * best.0;
    // A path has few alternative routes when layers are already
    // packed. Spend the extra trial on chains with idle wire slots.
    let dense = best.0 >= width * (width + 2) && (!line || width * best.1 >= 6 * best.0);
    // Reserve the intermediate CX budget for sparse devices with
    // idle slots. Never replace a trial already covered above.
    let partial = !dense
        && ops.len() <= 32
        && (4 * width..width * (width + 2)).contains(&best.0)
        && width * best.1 >= 6 * best.0
        && (line
            || target
                .0
                .graph
                .iter()
                .all(|neighbors| (1..=3).contains(&neighbors.len())));
    // Keep existing budgets disjoint. Longer paths and wider graphs
    // can spend more on resynthesis than they save on routing.
    let refine = width == 4 && refinement_window(&ops, line, best);
    if !(dense || line && short || partial || refine) || best.0 < 3 {
        return Ok(None);
    }
    if !super::two_qubit_blocks::supported_record(&ops)
        || ops.iter().any(|(_, w, p)| {
            w.iter().any(|&q| q >= width)
                || (w.len() == 2 && w[0] == w[1])
                || p.iter().any(|t| !t.is_finite() || t.abs() > 1e4)
        })
    {
        return Ok(None);
    }
    let transpose = line && short && best.0 <= width;
    let mut sign = 0.;
    let route = if line || partial || refine {
        // Short, nearly local chains may benefit from commuting in the
        // opposite time direction. Reflect only symmetric interactions
        // when routing overhead dominates.
        if transpose {
            let Some(delta) = transpose_operands(&mut ops) else {
                return Ok(None);
            };
            sign = delta;
            // U(-t, p, l) = U(t, p + pi, l - pi). Keep the original
            // polar angle to expose a different local pulse reduction.
            for (name, _, angles) in &mut ops {
                if name == "u3" {
                    angles[0] = -angles[0];
                    angles[1] += PI;
                    angles[2] -= PI;
                }
            }
        } else if refine {
            let complete = target
                .0
                .graph
                .iter()
                .all(|neighbors| neighbors.len() == width - 1);
            if !orient_for_synthesis(&mut ops, line, complete) {
                return Ok(None);
            }
        } else if partial {
            if !orient_subset(&mut ops, line) {
                return Ok(None);
            }
        } else if !reflect_interactions(&mut ops, best.0, 2) {
            return Ok(None);
        }
        retain_direct(width, &mut ops);
        let trials = if partial || refine { 1 } else { 4 };
        compile_word(py, &target.0, ops, seed, trials, true)?
    } else {
        restored_placement(py, target, ops, seed.wrapping_add(2), best.0, None)?
    };
    finish_retry(target, route, sign, transpose, refine, best)
}

fn finish_retry(
    target: &DeviceTopology,
    route: Option<DeviceWord>,
    sign: f64,
    transpose: bool,
    refine: bool,
    best: Score,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    let Some((gates, phase)) = schedule_retry(target, route, sign, transpose, refine)? else {
        return Ok(None);
    };
    let repair = phase % std::f64::consts::TAU != 0.;
    Ok(
        super::final_schedule::emitted_cost(&gates, target.0.graph.len(), repair)
            .filter(|&score| dominates(score, best))
            .map(|_| (gates, phase)),
    )
}

fn schedule_retry(
    target: &DeviceTopology,
    route: Option<DeviceWord>,
    sign: f64,
    transpose: bool,
    refine: bool,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use super::final_schedule::bidirectional_schedule;
    let width = target.0.graph.len();
    let Some((mut gates, layout, angle)) = route else {
        return Ok(None);
    };
    let mut phase = angle + sign;
    if !layout.iter().copied().eq(0..width) || !phase.is_finite() || gates.len() > 512 * 17 {
        return Ok(None);
    }
    if transpose {
        reverse_gates(&mut gates);
    }
    let repair = phase % std::f64::consts::TAU != 0.;
    if let Some(shorter) = super::commutative_cancellation::cancel_packed_cx(width, &gates)? {
        gates = shorter;
    }
    if let Some(shorter) = bidirectional_schedule(&gates, width, repair)? {
        gates = shorter;
    }
    if let Some(shorter) = compact_path_windows(target, &gates, repair)? {
        gates = shorter;
    }
    if refine {
        if let Some((shorter, scalar)) = resynthesize_schedule(target, &gates, phase)? {
            gates = shorter;
            phase = scalar;
        }
    }
    Ok(Some((gates, phase)))
}

/// Compare fully scheduled identity-layout routes under the original ceiling.
#[pyfunction]
pub(super) fn reflected_placement(
    py: Python<'_>,
    target: &DeviceTopology,
    ops: Vec<Operand>,
    seed: u64,
    ceiling: usize,
    baseline: (&[u8], bool),
) -> PyResult<Option<(Vec<u8>, f64)>> {
    py.detach(|| search_reflections(target, ops, seed, ceiling, baseline))
}

// Run only pure Rust work on the helper. A failed spawn leaves both
// jobs on the caller. Three slots bound speculation across Python threads.
fn overlap<A: Send, B>(
    background: impl FnOnce() -> A + Send,
    foreground: impl FnOnce() -> B,
) -> (A, B) {
    static SLOTS: [std::sync::Mutex<()>; 3] = [const { std::sync::Mutex::new(()) }; 3];
    let Some(_permit) = SLOTS.iter().find_map(|s| s.try_lock().ok()) else {
        return (background(), foreground());
    };
    let mut pending = Some(background);
    let (value, result) = std::thread::scope(|scope| {
        let worker = std::thread::Builder::new()
            .spawn_scoped(scope, || pending.take().unwrap()())
            .ok();
        let result = foreground();
        let value = worker.map(|handle| {
            handle
                .join()
                .unwrap_or_else(|e| std::panic::resume_unwind(e))
        });
        (value, result)
    });
    (value.unwrap_or_else(|| pending.take().unwrap()()), result)
}

fn refinement_window(ops: &[Operand], line: bool, best: Score) -> bool {
    !(line && ops.len() <= 16 && best.0 <= 12 && best.1 >= 2 * best.0)
        && ops.len() <= 32
        && (10..16).contains(&best.0)
        && 5 * best.1 >= 8 * best.0
}

// For a fixed refinement window, route generation does not depend on
// the incumbent. Check the actual window again after layout selection.
#[pyfunction]
pub(super) fn finish_sparse(
    py: Python<'_>,
    target: &DeviceTopology,
    ops: Vec<Operand>,
    seed: u64,
    ceiling: usize,
    packed: &[u8],
    phase: f64,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use super::final_schedule::emitted_cost;
    let width = target.0.graph.len();
    if width != 4 || ops.len() > 25 || !phase.is_finite() {
        return Ok(None);
    }
    let repair = |angle: f64| angle % std::f64::consts::TAU != 0.;
    let Some(initial) = emitted_cost(packed, width, repair(phase)) else {
        return Ok(None);
    };
    let line = target.0.path.is_some();
    let pairs = ops.iter().filter(|op| op.1.len() == 2).count();
    let symmetric = ops
        .iter()
        .filter(|op| matches!(op.0.as_str(), "cz" | "rxx" | "ryy"))
        .count();
    let rank = relabel_trial(&target.0, &ops, initial);
    let eligible =
        |score| symmetric >= 4 && 2 * symmetric >= pairs && refinement_window(&ops, line, score);
    // Reflection can bring a chain just outside the refinement budget
    // back into it. Speculate across that boundary only for dense
    // symmetric inputs. The actual window still decides acceptance.
    let boundary =
        line && initial.0 == 16 && symmetric >= 6 && 2 * symmetric >= pairs && ops.len() > 16;
    let refine = eligible(initial) || boundary;
    let mapped = rank.is_some() && !line;
    let layout = || -> PyResult<_> {
        let reflected =
            search_reflections(target, ops.clone(), seed, ceiling, (packed, repair(phase)))?;
        let (input, angle) = reflected
            .as_ref()
            .map_or((packed, phase), |(w, a)| (w.as_slice(), *a));
        Ok(resynthesize_schedule(target, input, angle)?.or(reflected))
    };
    // Neither candidate reads the incumbent until comparison. If a
    // window changes, discard the speculative work and use the ordinary
    // selection path. Always resolve ties in sequential order.
    let (result, (oriented, (remapped, correction))) = py.detach(|| {
        if !((10..16).contains(&initial.0) || boundary) || !(refine || mapped) {
            return (layout(), (Ok(None), (Ok(None), None)));
        }
        overlap(layout, || {
            let orient = || refine_candidate(target, ops.clone(), seed, line);
            let map = || {
                let trial = mapped_candidate(target, ops.clone(), rank.unwrap(), seed);
                // On short rings a second physical orientation can be ready
                // before layout selection. Only consume it if still eligible.
                let correction = match &trial {
                    Ok(Some((word, angle))) if pairs <= 4 && word.len() <= 96 * 17 => {
                        Some(correct_pair(target, word, *angle, seed))
                    }
                    _ => None,
                };
                (trial, correction)
            };
            if refine && mapped {
                overlap(orient, map)
            } else if refine {
                (orient(), (Ok(None), None))
            } else {
                (Ok(None), map())
            }
        })
    });
    let winner = result?;
    let (word, scalar) = winner
        .as_ref()
        .map_or((packed, phase), |(w, a)| (w.as_slice(), *a));
    let Some(mut bound) = emitted_cost(word, width, repair(scalar)) else {
        return Ok(winner);
    };
    if bound.0 < 10 && !(line && ops.len() <= 16) {
        return Ok(winner);
    }
    if ((10..16).contains(&initial.0) || boundary)
        && (10..16).contains(&bound.0)
        && (refine || mapped)
        && eligible(bound) == refine
        && relabel_trial(&target.0, &ops, bound) == rank
        && (!line || rank.is_none())
    {
        let mut best = winner;
        if let Some((gates, angle)) = oriented? {
            if let Some(score) = emitted_cost(&gates, width, repair(angle)) {
                if dominates(score, bound) {
                    best = Some((gates, angle));
                    bound = score;
                }
            }
        }
        return Ok(finish_mapped(py, target, remapped?, seed, bound, correction)?.or(best));
    }
    let retry = retry_closed_route(py, target, ops, seed, (word, repair(scalar)))?;
    Ok(retry.or(winner))
}

fn refine_candidate(
    target: &DeviceTopology,
    mut ops: Vec<Operand>,
    seed: u64,
    line: bool,
) -> PyResult<Option<(Vec<u8>, f64)>> {
    if !super::two_qubit_blocks::supported_record(&ops)
        || ops.iter().any(|(_, w, p)| {
            w.iter().any(|&q| q >= 4)
                || (w.len() == 2 && w[0] == w[1])
                || p.iter().any(|t| !t.is_finite() || t.abs() > 1e4)
        })
    {
        return Ok(None);
    }
    let complete = target.0.graph.iter().all(|row| row.len() == 3);
    if !orient_for_synthesis(&mut ops, line, complete) {
        return Ok(None);
    }
    retain_direct(4, &mut ops);
    let route = compile_native(&target.0, ops, seed, 1, true)?;
    schedule_retry(target, route, 0., false, true)
}

fn search_reflections(
    target: &DeviceTopology,
    mut ops: Vec<Operand>,
    seed: u64,
    ceiling: usize,
    baseline: (&[u8], bool),
) -> PyResult<Option<(Vec<u8>, f64)>> {
    use super::final_schedule::{bidirectional_schedule, emitted_cost};
    let width = target.0.graph.len();
    if !(4..=6).contains(&width) || ops.len() > 25 || baseline.0.len() > 512 * 17 {
        return Ok(None);
    }
    let Some(best) = emitted_cost(baseline.0, width, baseline.1) else {
        return Ok(None);
    };
    let sites = if ceiling <= TRANSPOSE_LIMIT.min(6 * width) {
        reversal_sites(&ops, best.0, width)
    } else {
        Vec::new()
    };
    let mut trials = Vec::with_capacity(1 + sites.len());
    if width == 4 || ceiling <= 2 * ops.len() {
        let mut reflected = ops.clone();
        if reflect_interactions(&mut reflected, best.0, 4) {
            let meetings = width == 4 && target.0.path.is_some() && ceiling >= TRANSPOSE_LIMIT;
            trials.push((reflected, meetings));
        }
    }
    for i in sites {
        ops[i].1.swap(0, 1);
        trials.push((ops.clone(), false));
        ops[i].1.swap(0, 1);
    }
    if trials.is_empty() {
        return Ok(None);
    }
    let parallel = width == 4
        && trials.len() >= 3
        && (ceiling >= 16 || target.0.path.is_none())
        && std::thread::available_parallelism().is_ok_and(|n| n.get() > 1);
    let evaluate = |(candidate, meetings)| -> PyResult<_> {
        let Some((mut word, layout, phase)) =
            placement_search(target, candidate, seed, ceiling, None, meetings)?
        else {
            return Ok(None);
        };
        if !layout.iter().copied().eq(0..width) || !phase.is_finite() || word.len() > 512 * 17 {
            return Ok(None);
        }
        let repair = phase % std::f64::consts::TAU != 0.;
        if let Some(short) = bidirectional_schedule(&word, width, repair)? {
            word = short;
        }
        if let Some(short) = compact_path_windows(target, &word, repair)? {
            word = short;
        }
        Ok(emitted_cost(&word, width, repair).map(|key| (key, word, phase)))
    };
    let mut bound = best;
    let mut winner = None;
    // The evolving bound is order sensitive. Never discard a local
    // runner-up before the preceding trials have been considered.
    for result in ordered_routes(trials, parallel, evaluate) {
        if let Some((key, word, phase)) = result? {
            if key < bound && key.1 <= bound.1 && key.2 <= bound.2 {
                bound = key;
                winner = Some((word, phase));
            }
        }
    }
    Ok(winner)
}

// Like SABRE's ordered_trials, keep the first chunk on the caller.
// Borrow the second chunk so a failed spawn can still run it locally.
fn ordered_routes<T: Send, R: Send>(
    mut jobs: Vec<T>,
    parallel: bool,
    run: impl Fn(T) -> R + Sync,
) -> Vec<R> {
    if !parallel || jobs.len() < 2 {
        return jobs.into_iter().map(run).collect();
    }
    let tail = jobs.split_off(jobs.len().div_ceil(2));
    let (later, mut results) = overlap(
        || tail.into_iter().map(&run).collect::<Vec<_>>(),
        || jobs.into_iter().map(&run).collect::<Vec<_>>(),
    );
    results.extend(later);
    results
}

// Reproduce the direct-embedding / SABRE decision on the optional route.
// The incumbent is already fully optimized and stays available to Python.
#[pyfunction(signature=(target,operands,seed,ceiling,limits=None))]
pub(super) fn restored_placement(
    py: Python<'_>,
    target: &DeviceTopology,
    operands: Vec<Operand>,
    seed: u64,
    ceiling: usize,
    limits: Option<(usize, usize)>,
) -> PyResult<Option<DeviceWord>> {
    py.detach(|| placement_search(target, operands, seed, ceiling, limits, false))
}

fn retain_direct(width: usize, operands: &mut Vec<Operand>) {
    let indices = super::local_reduction::direct_indices(width, operands, true);
    if indices.len() != operands.len() {
        let mut live = indices.into_iter().peekable();
        let mut i = 0;
        operands.retain(|_| {
            let keep = live.next_if_eq(&i).is_some();
            i += 1;
            keep
        });
    }
}

fn placement_search(
    target: &DeviceTopology,
    mut operands: Vec<Operand>,
    seed: u64,
    ceiling: usize,
    limits: Option<(usize, usize)>,
    meetings_only: bool,
) -> PyResult<Option<DeviceWord>> {
    let graph = &target.0.graph;
    let width = graph.len();
    if !(3..=8).contains(&width) || operands.len() > 256 || ceiling < 4 {
        return Ok(None);
    }
    let mut phase = 0.;
    for (name, w, p) in &mut operands {
        if w.iter().any(|&q| q >= width)
            || (w.len() == 2 && w[0] == w[1])
            || p.iter().any(|t| !t.is_finite())
        {
            return Ok(None);
        }
        if name == "phase" && p.len() == 1 {
            phase += p[0] * 0.5;
            *name = "rz".into();
        }
    }
    if !super::two_qubit_blocks::supported_record(&operands) {
        return Ok(None);
    }
    retain_direct(width, &mut operands);
    let Some((ops, adjustment)) = expand_products(operands, None) else {
        return Ok(None);
    };
    let distances = target
        .0
        .distance
        .get_or_init(|| super::static_pipeline::distances(graph));
    if distances[0].contains(&usize::MAX) {
        return Ok(None);
    }
    let phase = phase + adjustment;
    let original = Embedding::new();
    let mut original_search = PlacementSearch {
        capture_restore: true,
        ..Default::default()
    };
    let track = limits.is_some();
    let route = |word: &[Operand], plan: &Embedding, seed, mode: PlacementMode<'_>| {
        route_placement(target, word, phase, seed, ceiling, distances, plan, mode)
    };
    if meetings_only {
        let reduced = simplify_before_layout(width, &ops);
        let word = reduced.as_deref().unwrap_or(&ops);
        let Some(events) = target
            .0
            .path
            .as_deref()
            .and_then(|line| meeting_routes(line, word))
        else {
            return Ok(None);
        };
        return route(word, &original, seed, PlacementMode::Alternate(events));
    }
    let incumbent = route(
        &ops,
        &original,
        seed,
        PlacementMode::Normal(track.then_some(&mut original_search)),
    )?;
    let short = simplify_before_layout(width, &ops);
    if short.is_none() && original_search.replay.draws.is_empty() && target.0.path.is_none() {
        return Ok(incumbent);
    }
    let mut best = limits.map(|(depth, size)| (ceiling, depth, size));
    let score = |candidate: &DeviceWord| {
        let repair = if candidate.2 % std::f64::consts::TAU == 0. {
            0
        } else {
            2
        };
        packed_cost(&candidate.0, width, Some(repair))
    };
    let admissible = |key: (usize, usize, usize), bound: (usize, usize, usize)| {
        key < bound && key.1 <= bound.1 && key.2 <= bound.2
    };
    if let Some(ref current) = incumbent {
        let key = score(current)?;
        if best.is_none_or(|bound| admissible(key, bound)) {
            best = Some(key);
        }
    }
    let reduced = Embedding::new();
    let mut reduced_search = PlacementSearch::default();
    let mut retry = (&ops, &original, &mut original_search);
    if let Some(ref short) = short {
        let plan = if same_interactions(&ops, short) {
            &original
        } else {
            &reduced
        };
        if let Some(option) = route(
            short,
            plan,
            seed,
            PlacementMode::Normal(track.then_some(&mut reduced_search)),
        )? {
            let key = score(&option)?;
            if best.is_none_or(|bound| admissible(key, bound)) {
                return Ok(Some(option));
            }
            if !reduced_search.replay.draws.is_empty() || target.0.path.is_some() {
                retry = (short, plan, &mut reduced_search);
            }
        }
    }
    let Some((depth, size)) = limits else {
        return Ok(incumbent);
    };
    let bound = (ceiling, depth, size);
    // Never replace a successful placement. If the original restore
    // has a distinct minimum-swap ordering, reuse its routed body.
    if best != Some(bound) {
        return Ok(incumbent);
    }
    let (word, plan, search) = retry;
    let mut meeting = None;
    let alternative = if let Some(line) = &target.0.path {
        let reversed = search.reversed;
        let primary = if !original_search.alternate.is_empty() {
            Some((
                &ops,
                &original,
                PlacementMode::Alternate(original_search.alternate),
            ))
        } else if !reversed && incumbent.is_some() {
            Some((word, plan, PlacementMode::Reverse))
        } else {
            None
        };
        if let Some(first) = primary {
            // On long paths the two fallback searches can overlap. Keep
            // the earlier restore first, even if the meeting finishes first.
            let concurrent = width == 6
                && ceiling >= 32
                && word.iter().filter(|(_, w, _)| w.len() == 2).count() <= 32
                && std::thread::available_parallelism().is_ok_and(|n| n.get() > 1);
            if concurrent {
                let mut results = ordered_routes(vec![Some(first), None], true, |job| {
                    if let Some((ops, layout, mode)) = job {
                        route(ops, layout, seed, mode)
                    } else if let Some(events) = meeting_routes(line, word) {
                        route(word, plan, seed, PlacementMode::Alternate(events))
                    } else {
                        Ok(None)
                    }
                })
                .into_iter();
                let earlier = results.next().unwrap()?;
                meeting = results.next();
                earlier
            } else {
                route(first.0, first.1, seed, first.2)?
            }
        } else {
            None
        }
    } else if let Some(next) = sabre::divergent_seed(seed, &search.replay.draws) {
        route(
            word,
            plan,
            next,
            PlacementMode::Replay(std::mem::take(&mut search.replay)),
        )?
    } else {
        None
    };
    if let Some(option) = alternative {
        if admissible(score(&option)?, bound) {
            return Ok(Some(option));
        }
    }
    let candidate = match meeting {
        Some(result) => result?,
        None => match target
            .0
            .path
            .as_deref()
            .and_then(|line| meeting_routes(line, word))
        {
            Some(events) => route(word, plan, seed, PlacementMode::Alternate(events))?,
            None => None,
        },
    };
    if let Some(option) = candidate {
        if admissible(score(&option)?, bound) {
            return Ok(Some(option));
        }
    }
    // Revisit a rejected placement only when depth alone prevents
    // acceptance. Reordering preserves gate count and scalar repair.
    if let Some(current) = &incumbent {
        let (gates, layout, angle) = current;
        let key = score(current)?;
        if key.0 < ceiling && key.1 > depth && key.2 <= size && gates.len() <= 512 * 17 {
            for reverse in [false, true] {
                let result = (critical_schedule(gates, reverse), layout.clone(), *angle);
                if admissible(score(&result)?, bound) {
                    return Ok(Some(result));
                }
            }
        }
    }
    Ok(incumbent)
}

// Adapt the identity, inverse and commutation sequence of initialize_level_two
// in tools/reference/native_pipeline/src/pipeline.rs to expanded logical gates.
// A full turn is retained: its phase is observable in the restored circuit.
fn simplify_before_layout(width: usize, ops: &[Operand]) -> Option<Vec<Operand>> {
    let live = super::local_reduction::reduce_pass(width, ops)?;
    if live.len() == ops.len() {
        return None;
    }
    Some(
        live.into_iter()
            .map(|(index, angle)| {
                let mut op = ops[index].clone();
                if let Some(t) = angle {
                    op.2[0] = t;
                }
                op
            })
            .collect(),
    )
}

// Per compilation only. A failed embedding is reusable too. The lowered
// gates, swap orientation and SABRE event stream still depend on the word.
type Embedding = std::sync::OnceLock<Option<(super::static_pipeline::Layout, Vec<sabre::Edge>)>>;

fn same_interactions(a: &[Operand], b: &[Operand]) -> bool {
    let pairs = |op: &Operand| op.1.len() == 2;
    a.iter()
        .filter(|op| pairs(op))
        .map(|op| &op.1)
        .eq(b.iter().filter(|op| pairs(op)).map(|op| &op.1))
}

#[derive(Default)]
struct PlacementSearch {
    replay: sabre::Replay,
    reversed: bool,
    capture_restore: bool,
    alternate: Vec<Vec<sabre::Event>>,
}

enum PlacementMode<'a> {
    Normal(Option<&'a mut PlacementSearch>),
    Replay(sabre::Replay),
    Reverse,
    Alternate(Vec<Vec<sabre::Event>>),
}

// On a path the endpoints of a nonlocal interaction can meet at any
// intervening edge. Keep a bounded frontier of distinct permutations.
// Track disjoint swaps in parallel and account for returning to identity.
fn meeting_routes(path: &[usize], ops: &[Operand]) -> Option<Vec<Vec<sabre::Event>>> {
    const BEAM: usize = 8;
    #[derive(Clone, Copy, Default)]
    struct Plan {
        tokens: [u8; 8],
        depth: [u16; 8],
        swaps: u16,
        home: u16,
        edges: [u8; 32],
    }
    impl Plan {
        fn position(&self, q: usize) -> usize {
            self.tokens.iter().position(|&x| x == q as u8).unwrap()
        }
        // Each adjacent swap changes the inversion count by exactly one.
        fn step(&mut self, i: usize) {
            let t = self.depth[i].max(self.depth[i + 1]) + 3;
            self.depth[i] = t;
            self.depth[i + 1] = t;
            self.swaps += 1;
            if self.tokens[i] < self.tokens[i + 1] {
                self.home += 1;
            } else {
                self.home -= 1;
            }
            self.tokens.swap(i, i + 1);
        }
        fn meet(&mut self, lo: usize, hi: usize, edge: usize) {
            for i in lo..edge {
                self.step(i);
            }
            for i in (edge + 1..hi).rev() {
                self.step(i);
            }
            let t = self.depth[edge].max(self.depth[edge + 1]) + 1;
            self.depth[edge] = t;
            self.depth[edge + 1] = t;
        }
        fn score(&self) -> u16 {
            3 * (self.swaps + self.home) + self.depth.iter().max().unwrap()
        }
    }
    let n = path.len();
    let mut rank = [0; 8];
    for (i, &q) in path.iter().enumerate() {
        rank[q] = i;
    }
    let initial = Plan {
        tokens: std::array::from_fn(|i| i as u8),
        ..Plan::default()
    };
    // The existing placement search validates the path and expanded operands.
    // Bound work before allocating any search state.
    if !ops
        .iter()
        .any(|(_, w, _)| w.len() == 2 && rank[w[0]].abs_diff(rank[w[1]]) > 1)
        || ops.iter().filter(|(_, w, _)| w.len() == 2).count() > 32
    {
        return None;
    }
    let mut frontier = Vec::with_capacity(BEAM);
    frontier.push(initial);
    let mut next: Vec<Plan> = Vec::with_capacity(BEAM);
    let mut count = 0;
    for (_, w, _) in ops.iter().rev() {
        if w.len() != 2 {
            continue;
        }

        for p in &frontier {
            let a = p.position(rank[w[0]]);
            let b = p.position(rank[w[1]]);
            for edge in a.min(b)..a.max(b) {
                let mut trial = *p;
                trial.meet(a.min(b), a.max(b), edge);
                trial.edges[count] = edge as u8;
                let key = trial.score();
                if next.len() == BEAM && next[BEAM - 1].score() <= key {
                    continue;
                }
                if let Some(i) = next.iter().position(|x| x.tokens == trial.tokens) {
                    if next[i].score() <= key {
                        continue;
                    }
                    next.remove(i);
                }
                if next.len() == BEAM {
                    next.pop();
                }
                let i = next.partition_point(|x| x.score() <= key);
                next.insert(i, trial);
            }
        }
        std::mem::swap(&mut frontier, &mut next);
        next.clear();
        count += 1;
    }
    // Replaying backwards makes the return swaps an entry permutation.
    // Reverse the events, retaining original indices and operand direction.
    let mut routes = Vec::with_capacity(3);
    for best in frontier.iter().take(3) {
        let mut plan = initial;

        let mut events = Vec::with_capacity(ops.len() + (best.swaps + best.home) as usize);
        let mut choices = best.edges.iter();
        for (index, (_, w, _)) in ops.iter().enumerate().rev() {
            if w.len() == 2 {
                let a = plan.position(rank[w[0]]);
                let b = plan.position(rank[w[1]]);
                let edge = *choices.next()? as usize;
                for i in (a.min(b)..edge).chain((edge + 1..a.max(b)).rev()) {
                    events.push((None, vec![path[i], path[i + 1]]));
                    plan.step(i);
                }
            }
            events.push((
                Some(index),
                w.iter().map(|&q| path[plan.position(rank[q])]).collect(),
            ));
        }
        let mut logical = vec![0; n];
        for (i, &q) in path.iter().enumerate() {
            logical[q] = path[plan.tokens[i] as usize];
        }
        events.extend(
            parallel_restore(path, &logical, 0)
                .into_iter()
                .map(|(a, b)| (None, vec![a, b])),
        );
        events.reverse();
        routes.push(events);
    }
    Some(routes)
}

fn route_placement(
    target: &DeviceTopology,
    ops: &[Operand],
    phase: f64,
    seed: u64,
    ceiling: usize,
    distances: &super::static_pipeline::Distances,
    plan: &Embedding,
    mut mode: PlacementMode<'_>,
) -> PyResult<Option<DeviceWord>> {
    let graph = &target.0.graph;
    let width = graph.len();
    let mut wires = Vec::new();
    if matches!(mode, PlacementMode::Normal(_) | PlacementMode::Reverse) {
        let Some(valid) = checked_wires(width, ops)? else {
            return Ok(None);
        };
        if !valid
            .iter()
            .any(|w| w.len() == 2 && !graph[w[0]].contains(&w[1]))
        {
            return Ok(None);
        }
        wires = valid;
    }

    let path = target.0.path.as_deref();
    let restore = |layout: &super::static_pipeline::Layout| {
        if let Some(line) = path {
            return parallel_restore(line, &layout.logical, 0);
        }
        let mut best = super::static_pipeline::restore(&mut layout.clone(), graph);
        for reverse in [false, true] {
            if let Some(short) = super::layout_restore::cycle_restore(
                &mut layout.clone(),
                graph,
                distances,
                reverse,
                best.len(),
            ) {
                if short.len() < best.len() {
                    best = short;
                }
            }
        }
        best
    };
    let mut choices = Vec::new();
    let consider = |choices: &mut Vec<Choice>, mut events: Vec<sabre::Event>| {
        orient_swaps(&mut events, ops, width);
        let (mut word, scalar) = lower(&events, ops);
        cancel_cx(&mut word, width);
        let score = cost(&word, width);
        if score.1 <= ceiling.saturating_add(width) {
            retain_scored(choices, word, scalar, score);
        }
        events
    };
    let swap = |(a, b)| (None, vec![a, b]);
    if matches!(mode, PlacementMode::Normal(_)) {
        if let Some((layout, entry)) = plan.get_or_init(|| {
            embedded_layout(graph, &wires, distances).map(|layout| {
                let entry = restore(&layout);
                (layout, entry)
            })
        }) {
            let body = wires
                .iter()
                .enumerate()
                .map(|(i, w)| (Some(i), w.iter().map(|&q| layout.physical[q]).collect()));
            consider(
                &mut choices,
                entry
                    .iter()
                    .rev()
                    .copied()
                    .map(swap)
                    .chain(body)
                    .chain(entry.iter().copied().map(swap))
                    .collect(),
            );
        }
    }
    if let PlacementMode::Alternate(events) = mode {
        for body in events {
            consider(&mut choices, body);
        }
    } else if let PlacementMode::Replay(saved) = mode {
        let (mut body, end, swaps) = saved.route(graph, distances.clone(), seed);
        let exit = restore(&end);
        if swaps.len() + exit.len() <= ceiling.saturating_add(width) {
            body.extend(exit.into_iter().map(swap));
            consider(&mut choices, body);
        }
    } else if choices.is_empty() {
        let mut order = wires;
        for reverse in [false, true] {
            if !reverse && matches!(mode, PlacementMode::Reverse) {
                continue;
            }
            if reverse {
                if !choices.is_empty() {
                    break;
                }
                order.reverse();
            }
            let record = match &mut mode {
                PlacementMode::Normal(Some(saved)) if reverse => {
                    saved.reversed = true;
                    saved.replay.draws.clear();
                    None
                }
                PlacementMode::Normal(Some(saved)) if path.is_none() => Some(&mut saved.replay),
                _ => None,
            };
            let Some((first, second)) =
                sabre::restored_trials(graph, &order, distances.clone(), path, seed, record)
            else {
                return Ok(None);
            };
            for (mut body, end, swaps) in std::iter::once(first).chain(second) {
                let exit = restore(&end);
                if swaps.len() + exit.len() > ceiling.saturating_add(width) {
                    continue;
                }
                let body_len = body.len();
                let exit_len = exit.len();
                body.extend(exit.into_iter().map(swap));
                if reverse {
                    body.reverse();
                    for (index, _) in &mut body {
                        if let Some(i) = index {
                            *i = ops.len() - 1 - *i;
                        }
                    }
                }
                let mut events = consider(&mut choices, body);
                if !reverse && exit_len > 1 {
                    if let (Some(line), PlacementMode::Normal(Some(saved))) = (path, &mut mode) {
                        if saved.capture_restore {
                            let odd = parallel_restore(line, &end.logical, 1);
                            // Compare undirected edges: orient_swaps may have
                            // changed the endpoints of the even suffix.
                            if odd
                                .iter()
                                .zip(&events[body_len..])
                                .any(|(&(a, b), (_, w))| {
                                    (w[0], w[1]) != (a, b) && (w[0], w[1]) != (b, a)
                                })
                            {
                                events.truncate(body_len);
                                reset_swap_order(&mut events, &swaps);
                                events.extend(odd.into_iter().map(swap));
                                saved.alternate.push(events);
                            }
                        }
                    }
                }
            }
        }

        if let PlacementMode::Normal(Some(saved)) = mode {
            if !saved.replay.draws.is_empty() {
                saved.replay.wires = order;
            }
        }
    }
    if choices.is_empty() {
        return Ok(None);
    }
    let (mut result, layout, scalar) = finish_choices(&target.0, choices, phase)?;
    if let Some(short) = super::commutative_cancellation::cancel_packed_cx(width, &result)? {
        result = short;
    }
    // The route has already passed the bounded admission test.
    // Restoration CXs can disappear in scheduling and resynthesis.
    // Compare the finalized word, including scalar repair, in the caller.
    let extra = if scalar % std::f64::consts::TAU == 0. {
        0
    } else {
        2
    };
    if let Some(short) = compact_schedule(target, &result, extra)? {
        result = short;
    }
    if let Some(short) = compact_swaps(target, &result, extra)? {
        result = short;
    }
    // A new placement can expose blocks absent from the incumbent.
    // Apply the same level-two passes before comparing complete routes.
    if let Some((optimized, adjusted)) = optimize_level_two(target, &result, scalar)? {
        return Ok(Some((optimized, layout, adjusted)));
    }
    Ok(Some((result, layout, scalar)))
}

// The expansion is identical except for operand labels. Reflect the
// whole span, including the two conjugating RZ pairs surrounding RYY.
#[derive(Clone, Copy)]
struct Reflection {
    start: usize,
    end: usize,
    pair: [usize; 2],
}

impl Reflection {
    fn apply(self, ops: &mut [Operand], wires: &mut [Vec<usize>]) {
        let [a, b] = self.pair;
        for i in self.start..self.end {
            for q in &mut ops[i].1 {
                debug_assert!(*q == a || *q == b);
                *q = if *q == a { b } else { a };
            }
            wires[i].copy_from_slice(&ops[i].1);
        }
    }
}

// On a fully connected device, reversing a symmetric interaction has
// no routing cost. It does change the control/target of its expansion,
// and therefore the available cancellations and single-wire runs.
#[pyfunction]
pub(super) fn symmetric_decompositions(
    py: Python<'_>,
    target: &DeviceTopology,
    mut ops: Vec<Operand>,
    seed: u64,
    mut best: (usize, usize, usize),
) -> PyResult<Option<DeviceWord>> {
    let width = target.0.graph.len();
    if !(2..=8).contains(&width)
        || ops.len() > 256
        || target.0.graph.iter().any(|row| row.len() != width - 1)
    {
        return Ok(None);
    }
    let mut correction = 0.;
    for (name, w, p) in &mut ops {
        if w.iter().any(|&q| q >= width)
            || (w.len() == 2 && w[0] == w[1])
            || p.iter().any(|t| !t.is_finite())
        {
            return Ok(None);
        }
        if name == "phase" && p.len() == 1 {
            correction += p[0] * 0.5;
            *name = "rz".into();
        }
    }
    if !ops
        .iter()
        .any(|op| matches!(op.0.as_str(), "cz" | "rxx" | "ryy"))
        || !super::two_qubit_blocks::supported_record(&ops)
    {
        return Ok(None);
    }
    let mut symmetric = Vec::new();
    let mut rotations = Vec::new();
    let Some((mut expanded, scalar)) = expand_tracked(ops, None, |item, rotation| {
        symmetric.push(item);
        if rotation {
            rotations.push(item);
        }
    }) else {
        return Ok(None);
    };
    let Some(mut wires) = checked_wires(width, &expanded)? else {
        return Ok(None);
    };
    py.detach(|| {
        let mut winner = None;
        let mut evaluate = |indices: &[Reflection]| -> PyResult<()> {
            for item in indices {
                item.apply(&mut expanded, &mut wires);
            }
            let (mut word, layout, mut phase) =
                route_word(&target.0, &expanded, &wires, seed, 8, true, scalar)?;
            for item in indices {
                item.apply(&mut expanded, &mut wires);
            }
            phase += correction;
            if let Some((short, adjusted)) = optimize_level_two(target, &word, phase)? {
                word = short;
                phase = adjusted;
            }
            let repair = if phase % std::f64::consts::TAU == 0. {
                0
            } else {
                2
            };
            let key = packed_cost(&word, width, Some(repair))?;
            if key < best && key.1 <= best.1 && key.2 <= best.2 {
                best = key;
                winner = Some((word, layout, phase));
            }
            Ok(())
        };
        evaluate(&symmetric)?;
        if symmetric.len() > 1 {
            for &i in rotations.iter().take(3) {
                evaluate(&[i])?;
            }
        }
        Ok(winner)
    })
}

/// Try a minimum-SWAP schedule in source order, including the return to identity.
/// The caller compares the finished, physically lowered result with its incumbent.
#[pyfunction]
pub(super) fn exact_path_word(
    py: Python<'_>,
    target: &DeviceTopology,
    operands: Vec<Operand>,
) -> PyResult<Option<DeviceWord>> {
    py.detach(|| exact_path(&target.0, operands))
}

fn exact_path(target: &Topology, operands: Vec<Operand>) -> PyResult<Option<DeviceWord>> {
    let width = target.graph.len();
    if !(4..=6).contains(&width)
        || target.path.is_none()
        || operands.len() > 256
        || operands
            .iter()
            .any(|op| op.2.iter().any(|x| !x.is_finite() || x.abs() > 1e4))
    {
        return Ok(None);
    }
    let Some((ops, scalar)) = expand_products(operands, None) else {
        return Ok(None);
    };
    let Some(wires) = checked_wires(width, &ops)? else {
        return Ok(None);
    };
    let mut choices = Vec::new();
    for reverse in [false, true] {
        let mut order = wires.clone();
        if reverse {
            order.reverse();
        }
        let Some(((mut events, _, _), restore)) =
            super::small_exact_route::path_route(&target.graph, &order)
        else {
            return Ok(None);
        };
        events.extend(restore.into_iter().map(|(a, b)| (None, vec![a, b])));
        if reverse {
            events.reverse();
            for (index, _) in &mut events {
                if let Some(i) = index {
                    *i = ops.len() - 1 - *i;
                }
            }
        }
        orient_swaps(&mut events, &ops, width);
        let (mut word, phase) = lower(&events, &ops);
        cancel_cx(&mut word, width);
        retain(&mut choices, word, phase, width);
    }
    finish_choices(target, choices, scalar).map(Some)
}

// Compress a local run only when the reconstructed operator agrees,
// including the phase contributed by X and SX in the device basis.
fn local_recipe(local: super::Matrix) -> Option<(Vec<(u8, f64)>, f64)> {
    use super::static_pipeline::RZ;
    use super::static_pulse_word::{close_run, SX, X};
    let mut gates = Vec::new();
    close_run(&mut vec![local], 0, &mut gates).ok()?;
    let mut result = Vec::new();
    let mut scalar = 0.;
    for (tag, _, _, theta) in gates {
        match tag {
            SX => {
                result.push((b'S', 0.));
                scalar += FRAC_PI_4;
            }
            X => {
                result.push((b'X', 0.));
                scalar += FRAC_PI_2;
            }
            RZ if theta.abs() > 2e-14 => result.push((b'Z', theta)),
            RZ => (),
            _ => return None,
        }
    }
    let actual = super::product(result.iter().map(|&(tag, t)| pulse_matrix(tag, t)));
    let pairs = [
        (local.0, actual.0),
        (local.1, actual.1),
        (local.2, actual.2),
        (local.3, actual.3),
    ];
    let overlap: num_complex::Complex64 = pairs.iter().map(|&(a, b)| a * b.conj()).sum();
    let factor = num_complex::Complex64::from_polar(1., overlap.arg());
    pairs
        .iter()
        .all(|&(a, b)| (a - b * factor).norm() < 3e-14)
        .then_some((result, overlap.arg() - scalar))
}

pub(super) fn pulse_matrix(tag: u8, t: f64) -> super::Matrix {
    super::rotation_matrix(match tag {
        b'S' => (true, FRAC_PI_2),
        b'X' => (true, PI),
        b'Z' => (false, t),
        _ => unreachable!(),
    })
}

// Repeated local runs occur on both sides of a CX and across
// successive optimization rounds. Keep only exact matches. The worker
// retains at most 128 runs of at most 64 pulses each.
type LocalRun = Vec<(u8, f64)>;
struct RunCache {
    slots: [Option<(LocalRun, Option<(LocalRun, f64)>)>; 128],
}

impl Default for RunCache {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
        }
    }
}

impl RunCache {
    fn reduction(&mut self, run: &[(u8, f64)]) -> Option<&(LocalRun, f64)> {
        let hash = run.iter().fold(0u64, |h, &(tag, t)| {
            h.rotate_left(7) ^ t.to_bits() ^ u64::from(tag)
        });
        // Adjacent runs often differ only in a sign bit or in their
        // first rotation. Mix both halves before selecting a slot.
        let mixed = (hash ^ (hash >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        // Two ways keep colliding runs from evicting one another
        // during successive Pauli trials. Keep the last hit first.
        let index = (mixed >> 58) as usize * 2;
        let ways = &mut self.slots[index..index + 2];
        let hit = ways.iter().position(|slot| {
            slot.as_ref().is_some_and(|(key, _)| {
                key.len() == run.len()
                    && key
                        .iter()
                        .zip(run)
                        .all(|(&(a, x), &(b, y))| a == b && x.to_bits() == y.to_bits())
            })
        });
        if hit != Some(0) {
            ways.swap(0, 1);
        }
        let slot = &mut ways[0];
        if hit.is_none() {
            let mut scalar = 0.;
            let local = super::product(run.iter().map(|&(tag, t)| {
                scalar += match tag {
                    b'X' => FRAC_PI_2,
                    b'S' => FRAC_PI_4,
                    _ => 0.,
                };
                pulse_matrix(tag, t)
            }));
            let reduced = local_recipe(local)
                .filter(|(short, _)| short.len() < run.len())
                .map(|(short, adjust)| (short, scalar + adjust));
            *slot = Some((run.to_vec(), reduced));
        }
        slot.as_ref()?.1.as_ref()
    }
}

thread_local! {
    static RUNS: std::cell::RefCell<RunCache> = std::cell::RefCell::default();
}

impl RunCache {
    fn fold_local<'a>(&'a mut self, run: &'a [(u8, f64)]) -> &'a [(u8, f64)] {
        if should_fold(run) {
            if let Some((short, _)) = self.reduction(run) {
                return short;
            }
        }
        run
    }
}

fn should_fold(run: &[(u8, f64)]) -> bool {
    run.len() <= 64
        && (run.len() >= 3
            || run
                .iter()
                .any(|&(tag, t)| tag == b'Z' && (t.abs() < 2e-14 || t.abs() >= 2. * PI - 2e-14)))
}

fn fold_pulses(word: &[u8], width: usize) -> (Vec<u8>, f64) {
    // Consecutive basis trials reuse the per-wire buffers. Every flush
    // clears its run, including the final flush on idle wires.
    thread_local! {
        static PENDING: std::cell::RefCell<[LocalRun; 8]> = std::cell::RefCell::default();
    }
    RUNS.with_borrow_mut(|runs| {
        if width <= 8 && word.len() <= 512 * 17 {
            PENDING.with_borrow_mut(|pending| fold_cached(word, width, runs, &mut pending[..width]))
        } else {
            fold_cached(word, width, runs, &mut vec![Vec::new(); width])
        }
    })
}

fn fold_cached(
    word: &[u8],
    width: usize,
    cache: &mut RunCache,
    pending: &mut [LocalRun],
) -> (Vec<u8>, f64) {
    let mut out = Vec::with_capacity(word.len());
    pending.iter_mut().for_each(Vec::clear);
    let mut phase = 0.;
    let mut flush = |q: usize, out: &mut Vec<u8>, pending: &mut [Vec<(u8, f64)>]| {
        let run = &mut pending[q];
        if run.is_empty() {
            return;
        }
        if should_fold(run) {
            if let Some((short, adjust)) = cache.reduction(run) {
                phase += adjust;
                for &(tag, t) in short {
                    push(out, tag, q, 0, t);
                }
                run.clear();
                return;
            }
        }
        for (tag, t) in run.drain(..) {
            push(out, tag, q, 0, t);
        }
    };
    for gate in word.chunks_exact(17) {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] == b'C' {
            let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
            flush(a, &mut out, pending);
            flush(b, &mut out, pending);
            out.extend_from_slice(gate);
        } else {
            pending[a].push((gate[0], f64::from_le_bytes(gate[9..17].try_into().unwrap())));
        }
    }
    for q in 0..width {
        flush(q, &mut out, pending);
    }
    (out, phase)
}

// Reverse whole records without copying a second packed word.
pub(super) fn reverse_gates(mut word: &mut [u8]) {
    debug_assert_eq!(word.len() % 17, 0);
    while word.len() >= 34 {
        let (first, rest) = word.split_at_mut(17);
        let (middle, last) = rest.split_at_mut(rest.len() - 17);
        first.swap_with_slice(last);
        word = middle;
    }
}

// SX and X commute through CX on its target. Count quarter turns
// modulo four: SX squared is exactly X, including global phase.
fn shift_x(word: &[u8], width: usize, reverse: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(word.len());
    let mut local = [0u8; 8];
    let mut large;
    let pending = if width <= 8 {
        &mut local[..width]
    } else {
        large = vec![0u8; width];
        &mut large[..]
    };
    let flush = |out: &mut Vec<u8>, a: usize, pending: &mut [u8]| {
        if pending[a] & 1 != 0 {
            push(out, b'S', a, 0, 0.);
        }
        if pending[a] & 2 != 0 {
            push(out, b'X', a, 0, 0.);
        }
        pending[a] = 0;
    };
    let size = word.len() / 17;
    for offset in 0..size {
        let i = if reverse { size - 1 - offset } else { offset };
        let gate = &word[i * 17..(i + 1) * 17];
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] == b'S' || gate[0] == b'X' {
            pending[a] = (pending[a] + if gate[0] == b'S' { 1 } else { 2 }) % 4;
        } else {
            flush(&mut out, a, pending);
            out.extend_from_slice(gate);
        }
    }
    for a in 0..width {
        flush(&mut out, a, pending);
    }
    if reverse {
        reverse_gates(&mut out);
    }
    out
}

// Commute an exact X^x Z^z frame through the pulse stream. In the
// backwards scan we conjugate by adjoints and invert the result again.
// In particular SX Z SX† = -i XZ, so both scans subtract pi/2.
fn propagate_paulis(word: &[u8], width: usize, reverse: bool) -> (Vec<u8>, f64) {
    let mut out = Vec::with_capacity(word.len());
    let mut local = [false; 16];
    let mut large;
    let frames = if width <= 8 {
        &mut local[..2 * width]
    } else {
        large = vec![false; 2 * width];
        &mut large[..]
    };
    let (x, z) = frames.split_at_mut(width);
    let mut quarters = 0i64;
    let size = word.len() / 17;
    for offset in 0..size {
        let i = if reverse { size - 1 - offset } else { offset };
        let gate = &word[i * 17..(i + 1) * 17];
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        match gate[0] {
            b'X' => {
                x[a] ^= true;
                continue;
            }
            b'Z' => {
                let theta = f64::from_le_bytes(gate[9..17].try_into().unwrap());
                let angle = if x[a] { -theta } else { theta };
                if angle.abs() == PI {
                    z[a] ^= true;
                    quarters -= if angle > 0. { 1 } else { -1 };
                } else {
                    push(&mut out, b'Z', a, 0, angle);
                }
                continue;
            }
            b'S' if z[a] => {
                x[a] ^= true;
                quarters -= 1;
            }
            b'C' => {
                let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
                x[b] ^= x[a];
                z[a] ^= z[b];
            }
            _ => (),
        }
        out.extend_from_slice(gate);
    }
    for a in 0..width {
        if z[a] {
            push(&mut out, b'Z', a, 0, if reverse { -PI } else { PI });
            quarters += if reverse { -1 } else { 1 };
        }
        if x[a] {
            push(&mut out, b'X', a, 0, 0.);
        }
    }
    if reverse {
        reverse_gates(&mut out);
    }
    (out, (quarters % 4) as f64 * FRAC_PI_2)
}

fn lower(events: &[sabre::Event], operands: &[Operand]) -> (Vec<u8>, f64) {
    lower_order(
        events
            .iter()
            .map(|(index, placed)| (*index, placed.as_slice())),
        operands,
    )
}

fn lower_order<'a>(
    events: impl ExactSizeIterator<Item = (Option<usize>, &'a [usize])>,
    operands: &[Operand],
) -> (Vec<u8>, f64) {
    let mut word = Vec::with_capacity(3 * 17 * events.len());
    let mut phase = 0.0;
    for (index, placed) in events {
        let a = placed[0];
        let Some(index) = index else {
            let b = placed[1];

            for (left, right) in [(a, b), (b, a), (a, b)] {
                push(&mut word, b'C', left, right, 0.0);
            }
            continue;
        };
        let (name, _, angles) = &operands[index];
        match name.as_str() {
            "cx" => push(&mut word, b'C', a, placed[1], 0.0),
            "sx" => push(&mut word, b'S', a, 0, 0.0),
            "x" => push(&mut word, b'X', a, 0, 0.0),
            "rz" => push(&mut word, b'Z', a, 0, angles[0]),
            "h" => {
                push(&mut word, b'Z', a, 0, FRAC_PI_2);
                push(&mut word, b'S', a, 0, 0.0);
                push(&mut word, b'Z', a, 0, FRAC_PI_2);
                phase += FRAC_PI_4;
            }
            "rx" | "ry" => {
                // SX = exp(i pi/4) RX(pi/2). Preserve absolute phase.
                let before = if name == "rx" { FRAC_PI_2 } else { 0.0 };
                if before != 0.0 {
                    push(&mut word, b'Z', a, 0, before);
                }
                push(&mut word, b'S', a, 0, 0.0);
                push(&mut word, b'Z', a, 0, angles[0] - PI);
                push(&mut word, b'S', a, 0, 0.0);
                push(&mut word, b'Z', a, 0, -PI - before);
                phase += FRAC_PI_2;
            }
            _ => unreachable!(),
        }
    }

    (word, phase)
}

// On a bidirectional edge, orient each SWAP so its boundary CX can
// cancel a neighboring logical CX. Disjoint intervening operations are
// allowed. The packed-word pass still verifies both operands.
// A second restoration must see the same initial SWAP orientation
// as a fresh SABRE event list, including the reversed operand convention.
fn reset_swap_order(events: &mut [sabre::Event], swaps: &[sabre::Edge]) {
    let mut edges = swaps.iter();
    for (index, w) in events {
        if index.is_none() {
            let &(a, b) = edges.next().expect("one edge per SABRE swap");
            w.copy_from_slice(&[b, a]);
        }
    }
    debug_assert!(edges.next().is_none());
}

fn orient_swaps(events: &mut [sabre::Event], ops: &[Operand], width: usize) {
    for reverse in [false, true] {
        let mut local = [None; 8];
        let mut large;
        let adjacent = if width <= 8 {
            &mut local[..width]
        } else {
            large = vec![None; width];
            &mut large[..]
        };
        for i in 0..events.len() {
            let pos = if reverse { events.len() - 1 - i } else { i };
            let (index, w) = &mut events[pos];
            if index.is_none() {
                let (a, b) = (w[0], w[1]);
                if adjacent[a] == Some((b, a)) && adjacent[b] == adjacent[a] {
                    w.swap(0, 1);
                }
            }
            let cx = index.filter(|&j| ops[j].0 == "cx").map(|_| (w[0], w[1]));
            for &q in w.iter() {
                adjacent[q] = cx;
            }
        }
    }
}

// Sort the remaining tokens in parallel on a line. Each exchanged
// inversion costs one SWAP, so both parities have the minimum count.
// Use the physical path order, which need not match the vertex numbers.
pub(super) fn parallel_restore(
    path: &[usize],
    layout: &[usize],
    parity: usize,
) -> Vec<sabre::Edge> {
    let mut rank = vec![0; path.len()];
    for (i, &q) in path.iter().enumerate() {
        rank[q] = i;
    }
    let mut tokens: Vec<_> = path.iter().map(|&q| rank[layout[q]]).collect();
    let mut swaps = Vec::new();
    let mut idle = 0;
    for step in 0..path.len() {
        let start = swaps.len();
        for i in ((step + parity) % 2..path.len() - 1).step_by(2) {
            if tokens[i] > tokens[i + 1] {
                swaps.push((path[i], path[i + 1]));
                tokens.swap(i, i + 1);
            }
        }
        idle = if start == swaps.len() { idle + 1 } else { 0 };
        if idle == 2 {
            break;
        }
    }
    debug_assert!(tokens.is_sorted());
    swaps
}

type Score = (usize, usize, usize);
type Choice = (Score, Vec<u8>, f64);

// Retain the non-dominated CX/depth tradeoffs for the final pulse pass.
// Cap memory for long words independently of the requested trial count.
fn retain(choices: &mut Vec<Choice>, word: Vec<u8>, phase: f64, width: usize) {
    let score = cost(&word, width);
    retain_scored(choices, word, phase, score);
}

fn retain_scored(choices: &mut Vec<Choice>, word: Vec<u8>, phase: f64, score: Score) {
    if choices
        .iter()
        .any(|(s, _, _)| s.1 <= score.1 && s.2 <= score.2)
    {
        return;
    }
    choices.retain(|(s, _, _)| score.1 > s.1 || score.2 > s.2);
    choices.push((score, word, phase));
    if choices.len() > 6 {
        choices.sort_by_key(|c| c.0);
        choices.truncate(6);
    }
}

// RZ can cross a CX control but never its target. Delay it until the
// next noncommuting operation on that wire. Reversed traversal uses the
// same commutation law, without taking an adjoint or negating angles.
fn shift_z(word: &[u8], width: usize, reverse: bool) -> Vec<u8> {
    let mut result = Vec::with_capacity(word.len());
    let mut local = [0.; 8];
    let mut large;
    let pending = if width <= local.len() {
        &mut local[..width]
    } else {
        large = vec![0.; width];
        &mut large[..]
    };
    let flush = |out: &mut Vec<u8>, q: usize, pending: &mut [f64]| {
        let theta = std::mem::take(&mut pending[q]);
        if theta != 0. {
            push(out, b'Z', q, 0, theta);
        }
    };
    let size = word.len() / 17;
    for offset in 0..size {
        let i = if reverse { size - 1 - offset } else { offset };
        let gate = &word[i * 17..(i + 1) * 17];
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] == b'Z' {
            let theta = f64::from_le_bytes(gate[9..17].try_into().unwrap());
            if theta.abs() > 1e4 {
                return word.to_vec();
            }
            let total = pending[a] + theta;
            if total.abs() > 1e4 {
                return word.to_vec();
            }
            pending[a] = total;
            continue;
        }
        let q = if gate[0] == b'C' {
            u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize
        } else {
            a
        };
        flush(&mut result, q, pending);
        result.extend_from_slice(gate);
    }
    for q in 0..width {
        flush(&mut result, q, pending);
    }
    if reverse {
        reverse_gates(&mut result);
    }
    result
}

// A closed search fixes the logical word and starts at identity. The
// operation indices and ordered SWAPs therefore determine every placement.
// MAX cannot be a wire index (the device width is bounded by u32::MAX).
fn route_key(events: &[sabre::Event]) -> Vec<(usize, usize)> {
    events
        .iter()
        .map(|(index, wires)| match index {
            Some(i) => (*i, usize::MAX),
            None => (wires[0], wires[1]),
        })
        .collect()
}

fn closed_route(
    target: &Topology,
    wires: &[Vec<usize>],
    ops: &[Operand],
    seed: u64,
    trials: usize,
    choices: &mut Vec<Choice>,
) -> Option<()> {
    let graph = &target.graph;
    let path = &target.path;
    if wires
        .iter()
        .all(|w| w.len() == 1 || graph[w[0]].contains(&w[1]))
    {
        let order = sabre::adjacent_order(graph.len(), wires);
        let (mut word, phase) = lower_order(
            order.into_iter().map(|i| (Some(i), wires[i].as_slice())),
            ops,
        );
        cancel_cx(&mut word, graph.len());
        retain(choices, word, phase, graph.len());
        return Some(());
    }

    // Keep the same width bound as the thread-local distance cache.
    let distances = if graph.len() <= 256 {
        target
            .distance
            .get_or_init(|| super::static_pipeline::distances(graph))
            .clone()
    } else {
        super::static_pipeline::distances(graph)
    };

    for reverse in [false, true] {
        let reversed;
        let order = if reverse {
            reversed = wires.iter().rev().cloned().collect::<Vec<_>>();
            reversed.as_slice()
        } else {
            wires
        };
        let mut seen = Vec::new();
        let mut large_seen = std::collections::HashSet::new();
        let sabre = sabre::closed_trials(graph, order, distances.clone(), seed, trials)?;
        let alternatives = graph.len() <= 16
            && order.len() <= 256
            && order
                .iter()
                .any(|w| w.len() == 2 && !graph[w[0]].contains(&w[1]));
        let budget = order.len().saturating_mul(graph.len());
        let lookahead = alternatives
            .then(|| super::restored_lookahead_route::route(graph, order, budget))
            .flatten();
        let exact = if alternatives && graph.len() <= 4 {
            super::small_exact_route::route(graph, order, budget).map(|r| r.0)
        } else {
            None
        };
        for (mut events, layout, swaps) in sabre.chain(lookahead).chain(exact) {
            if swaps.is_empty() && !reverse {
                let (mut word, phase) = lower(&events, ops);
                cancel_cx(&mut word, graph.len());
                retain(choices, word, phase, graph.len());
                return Some(());
            }
            // For the usual eight trials, comparing contiguous keys avoids
            // hashing every event. Bound linear scans for larger trial counts.
            let key = route_key(&events);
            if trials <= 8 {
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
            } else if !large_seen.insert(key) {
                continue;
            }
            let restore = super::static_pipeline::restore_route(&layout, graph, &swaps);
            let mut endings = vec![restore];
            if let Some(line) = path {
                for parity in 0..2 {
                    let parallel = parallel_restore(line, &layout.logical, parity);
                    if !endings.contains(&parallel) {
                        endings.push(parallel);
                    }
                }
            }
            if reverse {
                events.reverse();
                for (index, _) in &mut events {
                    if let Some(i) = index {
                        *i = ops.len() - 1 - *i;
                    }
                }
            }
            let body_len = events.len();
            for ending in endings {
                events.truncate(body_len);
                let suffix = ending.into_iter().map(|(a, b)| (None, vec![a, b]));
                if reverse {
                    events.extend(suffix.rev());
                    events.rotate_left(body_len);
                } else {
                    events.extend(suffix);
                }
                orient_swaps(&mut events, ops, graph.len());
                let (mut word, phase) = lower(&events, ops);
                if reverse {
                    events.rotate_right(body_len);
                }
                cancel_cx(&mut word, graph.len());
                retain(choices, word, phase, graph.len());
            }
        }
    }
    Some(())
}

/// A routed SWAP may end with the same CX as the following interaction.
/// Each stack indexes only live packed instructions, including single-wire
/// pulses. Neither operand may be touched between the matching CX gates.
fn cancel_cx(word: &mut Vec<u8>, width: usize) {
    const SIZE: usize = 17;
    // A single-qubit pulse is a permanent barrier. For each CX link
    // back to the two previous heads so cancellation is constant time.
    let n = word.len() / SIZE;
    let mut local_heads = [usize::MAX; 8];
    let mut local_links = [(0, 0); 128];
    let mut wide;
    let mut long;
    let heads = if width <= local_heads.len() {
        &mut local_heads[..width]
    } else {
        wide = vec![usize::MAX; width];
        &mut wide[..]
    };
    // A link is read only after its gate has become the head of both wires.
    let previous = if n <= local_links.len() {
        &mut local_links[..n]
    } else {
        long = vec![(0, 0); n];
        &mut long[..]
    };
    let mut keep = None;
    for (i, gate) in word.chunks_exact(SIZE).enumerate() {
        let a = u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize;
        if gate[0] != b'C' {
            heads[a] = usize::MAX;
            continue;
        }
        let b = u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize;
        let j = heads[a];
        if j != usize::MAX && heads[b] == j && word[j * SIZE..j * SIZE + 9] == gate[..9] {
            (heads[a], heads[b]) = previous[j];
            let keep = keep.get_or_insert_with(|| vec![true; word.len() / SIZE]);
            keep[i] = false;
            keep[j] = false;
        } else {
            previous[i] = (heads[a], heads[b]);
            heads[a] = i;
            heads[b] = i;
        }
    }
    let Some(keep) = keep else { return };
    let mut end = 0;
    for (i, live) in keep.into_iter().enumerate() {
        if live {
            if end != i * SIZE {
                word.copy_within(i * SIZE..(i + 1) * SIZE, end);
            }
            end += SIZE;
        }
    }
    word.truncate(end);
}

// Encode a reversible binary map as four rows of four bits. A CX adds
// the control row to the target row. All generators are self-inverse.
const IDENTITY: usize = 0x8421;
fn apply_cx(state: usize, a: usize, b: usize) -> usize {
    state ^ (((state >> (4 * a)) & 15) << (4 * b))
}

fn linear_table(width: usize) -> &'static [(u8, u8)] {
    use std::sync::OnceLock;
    static TWO: OnceLock<Vec<(u8, u8)>> = OnceLock::new();
    static THREE: OnceLock<Vec<(u8, u8)>> = OnceLock::new();
    static FOUR: OnceLock<Vec<(u8, u8)>> = OnceLock::new();
    let table = match width {
        2 => &TWO,
        3 => &THREE,
        4 => &FOUR,
        _ => unreachable!(),
    };
    table.get_or_init(|| {
        // Each reachable map records its minimum distance to identity
        // and the last generator on one shortest path.
        let mut entries = vec![(u8::MAX, 0); 1 << 16];
        let mut queue = std::collections::VecDeque::from([IDENTITY]);
        entries[IDENTITY] = (0, 0);
        while let Some(state) = queue.pop_front() {
            for q in 1..width {
                for (a, b) in [(q - 1, q), (q, q - 1)] {
                    let next = apply_cx(state, a, b);
                    if entries[next].0 == u8::MAX {
                        entries[next] = (entries[state].0 + 1, (4 * a + b) as u8);
                        queue.push_back(next);
                    }
                }
            }
        }
        entries
    })
}

// Consider overlapping windows, stopping at every local pulse. Dynamic
// programming joins disjoint improvements without changing the placement.
fn linear_windows(word: &[u8], path: &[usize]) -> Option<Vec<u8>> {
    if path.len() < 3 {
        return None;
    }
    if !(2..word.len() / 17)
        .any(|i| word[17 * i] == b'C' && word[17 * (i - 1)] == b'C' && word[17 * (i - 2)] == b'C')
    {
        return None;
    }
    let width = path.len().min(4);
    let mut local_rank = [0usize; 8];
    let mut large_rank;
    let rank = if path.len() <= 8 {
        &mut local_rank[..path.len()]
    } else {
        large_rank = vec![0; path.len()];
        &mut large_rank[..]
    };
    for (i, &q) in path.iter().enumerate() {
        rank[q] = i;
    }
    let count = word.len() / 17;
    // Each transition consumes at most sixteen gates. Keep only the
    // next sixteen suffix costs and record decisions for actual savings.
    let mut cost = [0usize; 17];
    let mut steps = Vec::new();
    for i in (0..count).rev() {
        cost[i % 17] = cost[(i + 1) % 17] + 1;
        // A linear replacement needs at least three consecutive CXs.
        if i + 2 >= count
            || word[17 * i] != b'C'
            || word[17 * (i + 1)] != b'C'
            || word[17 * (i + 2)] != b'C'
        {
            continue;
        }
        let mut choice = None;
        let mut lo = usize::MAX;
        let mut hi = 0;
        let mut state = IDENTITY;
        for j in i..(i + 16).min(count) {
            let gate = &word[j * 17..j * 17 + 17];
            if gate[0] != b'C' {
                break;
            }
            let a = rank[u32::from_le_bytes(gate[1..5].try_into().unwrap()) as usize];
            let b = rank[u32::from_le_bytes(gate[5..9].try_into().unwrap()) as usize];
            let start = lo.min(a).min(b);
            hi = hi.max(a).max(b);
            if hi - start >= width {
                break;
            }
            // Rebase both rows and columns of the difference from identity
            // if the next interaction extends the window to the left.
            if start < lo && j > i {
                let shift = 5 * (lo - start);
                state = IDENTITY ^ (((state ^ IDENTITY) << shift) & 0xffff);
            }
            lo = start;
            state = apply_cx(state, a - lo, b - lo);
            if j < i + 2 {
                continue;
            }
            let span = hi - lo + 1;
            if span < 3 {
                continue;
            }
            let len = linear_table(span)[state].0 as usize;
            let trial = cost[(j + 1) % 17] + len;
            if trial < cost[i % 17] {
                choice = Some((i, j + 1, lo, state, span));
                cost[i % 17] = trial;
            }
        }
        if let Some(step) = choice {
            steps.push(step);
        }
    }
    if steps.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(cost[0] * 17);
    let mut i = 0;
    while let Some((start, end, lo, mut state, span)) = steps.pop() {
        if start < i {
            continue;
        }
        out.extend_from_slice(&word[i * 17..start * 17]);
        // A strict improvement of a <=16 gate window fits here.
        let mut reverse = [(0, 0); 16];
        let mut used = 0;
        while state != IDENTITY {
            let edge = linear_table(span)[state].1 as usize;
            let (a, b) = (edge / 4, edge % 4);
            reverse[used] = (path[lo + a], path[lo + b]);
            used += 1;
            state = apply_cx(state, a, b);
        }
        for &(a, b) in reverse[..used].iter().rev() {
            push(&mut out, b'C', a, b, 0.);
        }
        i = end;
    }
    out.extend_from_slice(&word[i * 17..]);
    debug_assert_eq!(out.len(), cost[0] * 17);
    Some(out)
}

// Convert the verified CZ decomposition into either CX orientation.
// Absorb the two target Hadamards into adjacent local factors before
// lowering to SX. Each local recipe reports its absolute phase.
#[pyfunction]
pub(super) fn product_pulses(
    matrix: super::unitary_synthesis::Matrix4,
    wires: [usize; 2],
    reverse: bool,
) -> Option<(Vec<Operand>, f64)> {
    let (gates, phase) = super::unitary_synthesis::synthesize(matrix)?;
    lower_product(&gates, phase, wires, reverse)
}

fn lower_product(
    gates: &[super::static_pipeline::Gate],
    mut phase: f64,
    wires: [usize; 2],
    reverse: bool,
) -> Option<(Vec<Operand>, f64)> {
    use super::static_pipeline::{CZ, RX};
    use super::static_pulse_word::hadamard;
    let t = if reverse { 0 } else { 1 };
    let mut out = Vec::new();
    let mut pending = [Vec::new(), Vec::new()];
    let flush = |pending: &mut [Vec<super::Matrix>; 2],
                 out: &mut Vec<Operand>,
                 phase: &mut f64|
     -> Option<()> {
        for (i, run) in pending.iter_mut().enumerate() {
            if run.is_empty() {
                continue;
            }
            let (recipe, delta) = local_recipe(super::product(run.drain(..)))?;
            *phase += delta;
            for (tag, theta) in recipe {
                let (name, params) = match tag {
                    b'S' => ("sx", vec![]),
                    b'X' => ("x", vec![]),
                    b'Z' => ("rz", vec![theta]),
                    _ => unreachable!(),
                };
                out.push((name.to_owned(), vec![wires[i]], params));
            }
        }
        Some(())
    };
    for &(tag, q, _, theta) in gates {
        if tag == CZ {
            pending[t].push(hadamard());
            flush(&mut pending, &mut out, &mut phase)?;
            out.push(("cx".to_owned(), vec![wires[1 - t], wires[t]], vec![]));
            pending[t].push(hadamard());
        } else {
            pending[q].push(super::rotation_matrix((tag == RX, theta)));
        }
    }
    flush(&mut pending, &mut out, &mut phase)?;
    Some((out, phase))
}

// Port of the level-two initialization order from native_pipeline/src/pipeline.rs.
// FlagQuantum represents a block by exact products rather than DAG unitary nodes.
// Try the reduced interactions and both product orientations before selection.
#[pyfunction]
pub(super) fn consolidated_routes(
    py: Python<'_>,
    target: &DeviceTopology,
    seed: u64,
    ops: Vec<Operand>,
) -> PyResult<Vec<(DeviceWord, Vec<f64>)>> {
    let width = target.0.graph.len();
    if width <= 16
        && ops.len() <= 256
        && ops.iter().any(|op| matches!(op.0.as_str(), "rxx" | "ryy"))
    {
        // Phase(t) = exp(i*t/2) RZ(t). Normalize only the optional route,
        // and account for each scalar exactly once, including folded gates.
        let mut word = ops;
        let mut phases = Vec::new();
        for (name, wires, angles) in &mut word {
            if wires.iter().any(|&q| q >= width)
                || (wires.len() == 2 && wires[0] == wires[1])
                || angles.iter().any(|t| !t.is_finite())
            {
                return Ok(Vec::new());
            }
            if name == "phase" && angles.len() == 1 {
                phases.push(angles[0] * 0.5);
                *name = "rz".into();
            }
        }
        if !super::two_qubit_blocks::supported_record(&word) {
            return Ok(Vec::new());
        }
        let Some(blocks) = super::two_qubit_blocks::rotation_blocks(width, &word) else {
            return Ok(Vec::new());
        };
        if blocks.is_empty() {
            return Ok(Vec::new());
        }
        let mut routes = route_products(py, &target.0, seed, word, blocks, false)?;
        for (_, corrections) in &mut routes {
            corrections.extend_from_slice(&phases);
        }
        return Ok(routes);
    }
    if width > 4096 || ops.len() > 256 || !super::two_qubit_blocks::supported_record(&ops) {
        return Ok(Vec::new());
    }
    // A two-qubit block needs at least two visits to the same unordered
    // pair to save a CX in the source alphabet accepted by reduce_bound_word.
    let mut pairs = std::collections::HashSet::new();
    if !ops.iter().any(|op| match op.1.as_slice() {
        &[a, b] => !pairs.insert((a.min(b), a.max(b))),
        _ => false,
    }) {
        return Ok(Vec::new());
    }
    let Some(reduced) = super::local_reduction::project_bound_word(py, width, &ops) else {
        return Ok(Vec::new());
    };
    let direct = super::local_reduction::direct_indices(width, &ops, true);
    if direct.iter().map(|&i| &ops[i]).eq(&reduced) {
        return Ok(Vec::new());
    }
    let mut routes = Vec::new();
    let before = direct.iter().filter(|&&i| ops[i].1.len() == 2).count();
    if reduced.iter().filter(|op| op.1.len() == 2).count() < before {
        if let Some(candidate) = compile_word(py, &target.0, reduced.clone(), seed, 8, true)? {
            routes.push((candidate, Vec::new()));
        }
    }
    if let Some(blocks) = super::two_qubit_blocks::targetless_blocks(width, reduced.clone()) {
        if !blocks.is_empty() {
            routes.extend(route_products(py, &target.0, seed, reduced, blocks, false)?);
        }
    }
    Ok(routes)
}

/// Try shorter target-independent products on a validated source word.
/// Leave the existing replay and its choice of anchors intact.
#[pyfunction]
pub(super) fn short_product_routes(
    py: Python<'_>,
    target: &DeviceTopology,
    seed: u64,
    mut ops: Vec<Operand>,
) -> PyResult<Vec<(DeviceWord, Vec<f64>)>> {
    let width = target.0.graph.len();
    if !(2..=8).contains(&width) || ops.len() > 256 {
        return Ok(Vec::new());
    }
    let mut phases = Vec::new();
    let mut seen = 0u64;
    let mut repeated = false;
    for (name, wires, params) in &mut ops {
        if wires.iter().any(|&q| q >= width)
            || params.iter().any(|t| !t.is_finite() || t.abs() >= 1e4)
        {
            return Ok(Vec::new());
        }
        if let &[a, b] = wires.as_slice() {
            if a == b
                || target
                    .0
                    .distance
                    .get_or_init(|| super::static_pipeline::distances(&target.0.graph))[a][b]
                    == usize::MAX
            {
                return Ok(Vec::new());
            }
            let bit = 1u64 << (8 * a.min(b) + a.max(b));
            repeated |= seen & bit != 0;
            seen |= bit;
        }
        if name == "phase" && params.len() == 1 {
            *name = "rz".into();
            phases.push(params[0] * 0.5);
        }
    }
    if !repeated || !super::two_qubit_blocks::supported_record(&ops) {
        return Ok(Vec::new());
    }
    let Some(blocks) = super::two_qubit_blocks::short_products(width, &ops) else {
        return Ok(Vec::new());
    };
    if blocks.is_empty() {
        return Ok(Vec::new());
    }
    let mut routes = route_products(py, &target.0, seed, ops, blocks, false)?;
    for (_, corrections) in &mut routes {
        corrections.extend_from_slice(&phases);
    }
    Ok(routes)
}

/// Assemble both orientations of validated product blocks in native memory.
/// Keep scalars separate for the caller's compensated phase summation.
#[pyfunction]
pub(super) fn product_routes(
    py: Python<'_>,
    width: usize,
    edges: &Bound<'_, PyAny>,
    seed: u64,
    ops: Vec<Operand>,
    blocks: Vec<super::two_qubit_blocks::Receipt>,
) -> PyResult<Vec<(DeviceWord, Vec<f64>)>> {
    let target = topology(width, edges)?;
    route_products(py, &target, seed, ops, blocks, true)
}

fn route_products(
    py: Python<'_>,
    target: &Topology,
    seed: u64,
    ops: Vec<Operand>,
    blocks: Vec<super::two_qubit_blocks::Receipt>,
    allow_equal: bool,
) -> PyResult<Vec<(DeviceWord, Vec<f64>)>> {
    // A raw circuit already has a routed incumbent. Only spend extra
    // trials on a product substitution that saves logical entanglers.
    // Verified matrix replays retain the original equal-cost alternative.
    let isolated = allow_equal
        && blocks.len() == 1
        && ops.iter().all(|op| !matches!(op.0.as_str(), "rxx" | "ryy"));
    // Both physical orientations lower the same two-qubit unitary.
    // Cache its decomposition locally, preserving source block order.
    let mut decompositions = Vec::with_capacity(blocks.len());
    let mut candidates = Vec::with_capacity(2);
    for reverse in [false, true] {
        let mut edits = vec![None; ops.len()];
        let mut phases = Vec::new();
        for (index, &(a, b, ref indices, matrix)) in blocks.iter().enumerate() {
            if !reverse {
                let Some(decomposition) = super::unitary_synthesis::synthesize(matrix) else {
                    return Ok(Vec::new());
                };
                decompositions.push(decomposition);
            }
            let (pulses, phase) = &decompositions[index];
            let Some((gates, scalar)) = lower_product(pulses, *phase, [a, b], reverse) else {
                return Ok(Vec::new());
            };
            let mut before = 0;
            let mut anchor = None;
            for &i in indices {
                let Some(op) = ops.get(i) else {
                    return Err(PyValueError::new_err("invalid product block index"));
                };
                if op.1.len() == 2 {
                    anchor = Some(i);
                    before += if matches!(op.0.as_str(), "rxx" | "ryy") {
                        2
                    } else {
                        1
                    };
                }
            }
            let after = gates.iter().filter(|op| op.0 == "cx").count();
            if after >= before && !(isolated && before == 2 && after == 2) {
                continue;
            }
            let Some(anchor) = anchor else { continue };
            for &i in indices {
                edits[i] = Some(Vec::new());
            }
            edits[anchor] = Some(gates);
            phases.push(scalar);
        }
        if !phases.is_empty() {
            let mut word = Vec::with_capacity(ops.len());
            for (op, edit) in ops.iter().zip(edits) {
                if let Some(gates) = edit {
                    word.extend(gates);
                } else {
                    word.push(op.clone());
                }
            }
            candidates.push((word, phases));
        }
    }
    // Both orientations have passed the same substitution checks. Only
    // pay for a helper when both long routes actually need compiling.
    let compile = |(word, phases)| {
        compile_native(target, word, seed, 8, true).map(|route| route.map(|value| (value, phases)))
    };
    let mut routes = Vec::with_capacity(candidates.len());
    if candidates.len() == 2 && target.graph.len() >= 6 && ops.len() >= 24 {
        let reverse = candidates.pop().unwrap();
        let forward = candidates.pop().unwrap();
        let (first, second) = py.detach(|| overlap(|| compile(forward), || compile(reverse)));
        routes.extend(first?);
        routes.extend(second?);
    } else {
        for candidate in candidates {
            routes.extend(py.detach(|| compile(candidate))?);
        }
    }
    Ok(routes)
}

#[cfg(test)]
mod tests;
