//! Wire-local cancellation for bound, unannotated source operations.
//! Return original indices to preserve source order and parameter identity.
use super::static_pipeline::Operand;
use pyo3::prelude::*;

fn axis(op: &Operand, wire: usize) -> u8 {
    match op.0.as_str() {
        "x" | "rx" => 1,
        "y" | "ry" => 2,
        "z" | "rz" | "cz" | "s" | "sdg" => 3,
        "cx" if wire == op.1[0] => 3,
        "cx" => 1,
        _ => 0,
    }
}

/// A shared control or a shared target commutes. Never cross a wire with
/// another axis. A removed entry exposes its predecessor on every operand.
#[pyfunction]
pub(super) fn reduce_local_word(
    width: usize,
    ops: Vec<Operand>,
) -> Option<Vec<(usize, Option<f64>)>> {
    reduce_pass(width, &ops)
}

pub(super) fn reduce_pass(width: usize, ops: &[Operand]) -> Option<Vec<(usize, Option<f64>)>> {
    let mut stacks = vec![Vec::<usize>::new(); width];
    let mut angles = vec![None; ops.len()];
    let mut live = vec![true; ops.len()];
    for (index, op) in ops.iter().enumerate() {
        if op.1.iter().any(|&q| q >= width) {
            return None;
        }
        match (op.0.as_str(), op.1.as_slice(), op.2.as_slice()) {
            ("cx" | "cz", [a, b], []) if a != b => (),
            ("h" | "x" | "y" | "z" | "s" | "sdg" | "opaque", [_], []) => (),
            ("rx" | "ry" | "rz", [_], [angle]) if angle.is_finite() && angle.abs() < 1e4 => {
                if *angle == 0.0 {
                    live[index] = false;
                    continue;
                }
                angles[index] = Some(*angle);
            }
            _ => return None,
        }
    }
    // Match the registry's ordering: exhaust immediate self inverses
    // before moving a gate through commuting neighbors.
    for commute in [false, true] {
        for stack in &mut stacks {
            stack.clear();
        }
        for (index, op) in ops.iter().enumerate() {
            if !live[index] {
                continue;
            }
            // A synthesized local unitary is an ordering boundary. It is
            // never an inverse candidate, even next to another such unitary.
            if op.0 == "opaque" {
                stacks[op.1[0]].push(index);
                continue;
            }
            let mut partner = None;
            for &wire in &op.1 {
                let mut matched = None;
                // Bound commuting scans on wide fan-outs. Let the general pass
                // manager handle words that exceed this small neighborhood.
                for (depth, &prior) in stacks[wire].iter().rev().enumerate() {
                    if depth >= 64 {
                        return None;
                    }
                    if !live[prior] {
                        continue;
                    }
                    let previous = &ops[prior];
                    // S is not self-inverse. Only cancel complementary phases.
                    let inverse = match op.0.as_str() {
                        "s" => "sdg",
                        "sdg" => "s",
                        name => name,
                    };
                    if inverse == previous.0 && op.1 == previous.1 {
                        matched = Some(prior);
                        break;
                    }
                    if !commute || axis(op, wire) == 0 || axis(op, wire) != axis(previous, wire) {
                        break;
                    }
                }
                if matched.is_none() || (partner.is_some() && partner != matched) {
                    partner = None;
                    break;
                }
                partner = matched;
            }
            if let Some(prior) = partner.filter(|_| commute || angles[index].is_none()) {
                live[index] = false;
                if let Some(theta) = angles[index] {
                    let sum = angles[prior]? + theta;
                    if sum.abs() >= 1e4 {
                        return None;
                    }
                    angles[prior] = Some(sum);
                    live[prior] = sum != 0.0;
                } else {
                    live[prior] = false;
                }
            } else {
                for &wire in &op.1 {
                    stacks[wire].push(index);
                }
            }
        }
    }
    Some(
        (0..ops.len())
            .filter(|&i| live[i])
            .map(|i| (i, angles[i]))
            .collect(),
    )
}

type Survivor = (usize, Option<f64>);
type Reduction = (Vec<Survivor>, Vec<super::standard_blocks::Edit>);

/// Track each wire as a parity of input bits. An RZ on a parity contributes
/// exp(-i theta Z_S / 2), so a weight-two term is exactly RZZ, including
/// its scalar phase. Only erase the CX network when it returns to identity.
#[pyfunction]
pub(super) fn compact_phase_word(
    py: Python<'_>,
    width: usize,
    ops: Vec<Operand>,
) -> Option<Vec<super::standard_blocks::Edit>> {
    py.detach(move || phase_polynomial(width, &ops))
}

fn phase_polynomial(width: usize, ops: &[Operand]) -> Option<Vec<super::standard_blocks::Edit>> {
    use std::collections::HashMap;
    if width > 128 || !ops.iter().any(|op| op.0 == "rz") {
        return None;
    }
    let identity: Vec<_> = (0..width).map(|q| 1u128 << q).collect();
    let mut parity = identity.clone();
    let mut epoch = vec![0usize; width];
    let mut terms = HashMap::new();
    let mut angles = vec![0.0; ops.len()];
    let mut output = vec![None; ops.len()];
    let mut removed = 0;
    for (index, (name, wires, params)) in ops.iter().enumerate() {
        if wires.iter().any(|&q| q >= width) {
            return None;
        }
        let (mask, theta) = match (name.as_str(), wires.as_slice(), params.as_slice()) {
            ("cx", [a, b], []) if a != b => {
                parity[*b] ^= parity[*a];
                removed += 1;
                continue;
            }
            ("rz", [a], [theta]) => (parity[*a], *theta),
            ("rzz", [a, b], [theta]) if a != b => (parity[*a] ^ parity[*b], *theta),
            ("h" | "x", [_], []) | ("swap", [_, _], []) => {
                if parity != identity || (wires.len() == 2 && wires[0] == wires[1]) {
                    return None;
                }
                // A non-diagonal gate only ends terms touching its wires.
                for &q in wires {
                    epoch[q] = index + 1;
                }

                continue;
            }
            _ => return None,
        };
        if !theta.is_finite() || theta.abs() > 1e4 || mask.count_ones() > 2 {
            return None;
        }
        let a = mask.trailing_zeros() as usize;
        let b = (127 - mask.leading_zeros()) as usize;
        let slot = *terms.entry((mask, epoch[a], epoch[b])).or_insert(index);
        if slot != index {
            removed += 1;
        }
        angles[slot] += theta;
        if angles[slot].abs() > 1e4 {
            return None;
        }
    }
    if parity != identity || removed == 0 {
        return None;
    }

    for ((mask, _, _), slot) in terms {
        let theta = angles[slot];
        if theta % (2. * std::f64::consts::TAU) == 0. {
            continue;
        }
        let a = mask.trailing_zeros() as usize;
        let b = (127 - mask.leading_zeros()) as usize;
        output[slot] = Some(if a == b {
            ("rz".to_owned(), vec![a], vec![theta])
        } else {
            ("rzz".to_owned(), vec![a, b], vec![theta])
        });
    }
    // Emit in input order, independent of the hash iteration order.
    Some(
        output
            .into_iter()
            .enumerate()
            .filter(|(i, item)| {
                matches!(ops[*i].0.as_str(), "rz" | "cx" | "rzz") && item.as_ref() != Some(&ops[*i])
            })
            .collect(),
    )
}

/// Keep original indices across rounds. Every non-final iteration deletes
/// at least one gate, including identity rotations exposed by a merge.
#[pyfunction]
pub(super) fn reduce_bound_word(
    py: Python<'_>,
    width: usize,
    mut ops: Vec<Operand>,
    compact: bool,
) -> Option<Reduction> {
    py.detach(move || {
        let mut origins: Vec<_> = (0..ops.len()).collect();
        let survivors = loop {
            let mut live = reduce_pass(width, &ops)?;
            live.retain(|(_, t)| t.is_none_or(|v| v % (2. * std::f64::consts::TAU) != 0.));
            if live.len() == ops.len() {
                for (i, _) in &mut live {
                    *i = origins[*i];
                }
                break live;
            }
            let mut cursor = 0;
            let mut index = 0;
            ops.retain_mut(|op| {
                let keep = live.get(cursor).is_some_and(|entry| entry.0 == index);
                if keep {
                    if let Some(theta) = live[cursor].1 {
                        op.2[0] = theta;
                    }
                    origins[cursor] = origins[index];
                    cursor += 1;
                }
                index += 1;
                keep
            });
            origins.truncate(cursor);
        };
        let edits = if compact {
            super::standard_blocks::compact_standard_blocks(width, ops).unwrap_or_default()
        } else {
            Vec::new()
        };
        Some((survivors, edits))
    })
}

/// Reconstruct the direct candidate using the same two ordered passes as
/// the IR: cancel adjacent involutions first, then complementary S phases.
/// Consolidated words also admit CY as an involution. Keep the original
/// source-candidate policy independent of this replay path.
pub(super) fn direct_indices(width: usize, ops: &[Operand], cancel_cy: bool) -> Vec<usize> {
    let mut live: Vec<usize> = (0..ops.len()).collect();
    let mut stacks = vec![Vec::<usize>::new(); width];
    let mut removed = vec![false; ops.len()];
    for phases in [false, true] {
        for stack in &mut stacks {
            stack.clear();
        }
        for &i in &live {
            let (name, wires, _) = &ops[i];
            let inverse = match (phases, name.as_str()) {
                (false, "x" | "y" | "z" | "h" | "cx" | "cz") => Some(name.as_str()),
                (false, "cy") if cancel_cy => Some("cy"),
                (true, "s") => Some("sdg"),
                (true, "sdg") => Some("s"),
                _ => None,
            };
            if let (Some(partner), Some(&prev)) = (inverse, stacks[wires[0]].last()) {
                if ops[prev].0 == partner
                    && ops[prev].1 == *wires
                    && wires.iter().all(|&q| stacks[q].last() == Some(&prev))
                {
                    for &q in wires {
                        stacks[q].pop();
                    }
                    removed[prev] = true;
                    removed[i] = true;
                    continue;
                }
            }
            for &q in wires {
                stacks[q].push(i);
            }
        }
        live.retain(|&i| !removed[i]);
    }
    live
}

/// An exact replay certifies the current named word including all angles.
/// Leave phase-polynomial rewrites and any further IR folds to Python.
#[pyfunction]
pub(super) fn source_candidate_indices(
    py: Python<'_>,
    width: usize,
    ops: Vec<Operand>,
    reference: Vec<Operand>,
) -> Option<Vec<usize>> {
    if !(1..=4096).contains(&width)
        || !(1..=256).contains(&ops.len())
        || ops.iter().any(|op| op.0 == "opaque")
    {
        return None;
    }
    let projected = project_bound_word(py, width, &ops)?;
    if projected != reference
        || phase_polynomial(width, &ops).is_some_and(|edits| !edits.is_empty())
    {
        return None;
    }
    Some(direct_indices(width, &ops, false))
}

/// Reconstruct the reduced operands in source order, including merged angles.
pub(super) fn project_bound_word(
    py: Python<'_>,
    width: usize,
    ops: &[Operand],
) -> Option<Vec<Operand>> {
    let (survivors, edits) = reduce_bound_word(py, width, ops.to_vec(), true)?;
    let mut projected: Vec<_> = survivors
        .into_iter()
        .map(|(i, angle)| {
            let mut op = ops[i].clone();
            if let Some(theta) = angle {
                op.2[0] = theta;
            }
            Some(op)
        })
        .collect();
    for (index, replacement) in edits {
        *projected.get_mut(index)? = replacement;
    }
    Some(projected.into_iter().flatten().collect())
}

// Treat routing exchanges as hard boundaries. A target Hadamard on
// each side of CX changes it to CZ. Only certify isolated rewrites:
// a SWAP or the end of the wire must fence at least one side of
// each operand so that a new diagonal cannot join a commuting run.
#[pyfunction]
pub(super) fn routed_conjugations(
    width: usize,
    ops: Vec<(String, Vec<usize>)>,
) -> Option<Vec<(usize, usize, usize)>> {
    let mut last = vec![None; width];
    let mut links = vec![[None; 2]; ops.len()];
    let mut next = vec![[None; 2]; ops.len()];
    for (i, (_, wires)) in ops.iter().enumerate() {
        if !matches!(wires.len(), 1 | 2) || (wires.len() == 2 && wires[0] == wires[1]) {
            return None;
        }
        for (slot, &q) in wires.iter().enumerate() {
            let entry = last.get_mut(q)?;
            if let Some((j, other)) = entry.replace((i, slot)) {
                links[i][slot] = Some(j);
                next[j][other] = Some(i);
            }
        }
    }
    let fence = |index: Option<usize>| index.is_none_or(|j| ops[j].0 == "swap");
    let mut used = vec![false; ops.len()];
    let mut edits = Vec::new();
    for (i, (name, wires)) in ops.iter().enumerate() {
        if name != "cx" || wires.len() != 2 {
            continue;
        }
        let (Some(a), Some(b)) = (links[i][1], next[i][1]) else {
            continue;
        };
        if ops[a].0 != "h" || ops[b].0 != "h" || ops[a].1.len() != 1 || ops[b].1.len() != 1 {
            continue;
        }
        if used[a]
            || used[b]
            || !(fence(links[i][0]) || fence(next[i][0]))
            || !(fence(links[a][0]) || fence(next[b][0]))
        {
            continue;
        }
        used[a] = true;
        used[b] = true;
        edits.push((a, i, b));
    }
    Some(edits)
}

#[cfg(test)]
mod replay_tests {
    use super::*;

    #[test]
    fn direct_cancellation_respects_both_wires_and_phase_order() {
        let op = |name: &str, q: &[usize]| (name.to_owned(), q.to_vec(), vec![]);
        let word = [
            op("cx", &[0, 1]),
            op("x", &[2]),
            op("cx", &[0, 1]),
            op("s", &[1]),
            op("h", &[1]),
            op("h", &[1]),
            op("sdg", &[1]),
            op("cx", &[0, 1]),
            op("z", &[1]),
            op("cx", &[0, 1]),
        ];
        assert_eq!(direct_indices(3, &word, false), vec![1, 7, 8, 9]);
    }
}
