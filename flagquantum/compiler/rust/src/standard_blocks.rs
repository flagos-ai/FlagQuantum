//! Exact rewrites in the public gate vocabulary. No opaque matrix nodes.
use super::static_pipeline::Operand;
use super::two_qubit_blocks::{one_qubit_matrix, Members};
use num_complex::Complex64;
use pyo3::prelude::*;

fn gate(name: &str, wires: &[usize], params: &[f64]) -> Operand {
    (name.to_owned(), wires.to_vec(), params.to_vec())
}

// The adjacent interactions are consecutive on both wires, even when
// operations on disjoint wires occur between the members of this block.
fn rewrite(ops: &[Operand], indices: &[usize], alternate: bool) -> Option<Vec<Operand>> {
    let (first, pair, _) = &ops[indices[0]];
    let (last, end, _) = &ops[*indices.last()?];
    let [a, b] = **pair else { return None };
    if indices.len() == 2 {
        if first == "cx" && last == "cx" && end[0] == b {
            return Some(vec![gate("dcx", pair, &[])]);
        }
        // ZX = iY, XZ = -iY. Correct that phase on the control.
        if first != last {
            let (cx, phase) = if first == "cx" {
                (pair, "s")
            } else {
                (end, "sdg")
            };
            return Some(vec![gate("cy", cx, &[]), gate(phase, &cx[..1], &[])]);
        }
        return None;
    }
    if indices.len() == 3 && first != last {
        let middle = &ops[indices[1]];
        let (cx, phase) = if first == "cx" {
            (pair, "s")
        } else {
            (end, "sdg")
        };
        if commute_single(middle, &ops[indices[0]]) {
            return Some(vec![
                middle.clone(),
                gate("cy", cx, &[]),
                gate(phase, &cx[..1], &[]),
            ]);
        }
        if commute_single(middle, &ops[indices[2]]) {
            return Some(vec![
                gate("cy", cx, &[]),
                gate(phase, &cx[..1], &[]),
                middle.clone(),
            ]);
        }
    }
    if indices.len() != 3 || first != last || (first == "cx" && pair != end) {
        return None;
    }
    let (name, wire, angles) = &ops[indices[1]];
    let q = wire[0];
    let other = if q == a { b } else { a };
    let local = |n: &str| gate(n, wire, &[]);
    let single = |n: &str| gate(n, &[other], &[]);
    let joint = |n: &str| gate(n, pair, angles);
    let controlled = |n: &str| gate(n, &[other, q], &[-2.0 * angles[0]]);
    let rotation = || ops[indices[1]].clone();
    // Conjugating a Pauli rotation rotates its generator. For Z⊗P use
    // R_P(t) followed by controlled R_P(-2t), with the same absolute phase.
    let result = match (first.as_str(), name.as_str(), q == a) {
        ("cx", "rx", true) => vec![joint("rxx")],
        ("cx", "rz", false) => vec![joint("rzz")],
        // Y⊗X can be obtained from XX on the control or YY on the
        // target. The latter lets neighboring control rotations run in parallel.
        ("cx", "ry", true) if alternate => vec![single("s"), joint("ryy"), single("sdg")],
        ("cx", "ry", true) => vec![local("sdg"), joint("rxx"), local("s")],
        ("cx", "ry", false) | ("cz", "ry", _) => vec![rotation(), controlled("cry")],
        ("cz", "rx", _) => vec![rotation(), controlled("crx")],
        ("cx", "x" | "y", true) => vec![local(name), single("x")],
        ("cx", "y" | "z", false) | ("cz", "x" | "y", _) => vec![local(name), single("z")],
        _ => return None,
    };
    Some(result)
}

fn matrix(op: &Operand) -> Option<super::Matrix> {
    let (name, _, params) = op;
    let [[a, b], [c, d]] = one_qubit_matrix(name, params)?;
    Some((a, b, c, d))
}

fn fold_run(ops: &[Operand], indices: &[usize]) -> Option<(Operand, f64)> {
    if indices.len() < 2 {
        return None;
    }
    let matrices = indices
        .iter()
        .map(|&j| matrix(&ops[j]))
        .collect::<Option<Vec<_>>>()?;
    let (a, b, c, d) = super::product(matrices.into_iter());
    let phase = if a.norm() < 1e-14 { 0. } else { a.arg() };
    let theta = 2. * c.norm().atan2(a.norm());
    let (phi, lambda) = if c.norm() < 1e-14 {
        (d.arg() - phase, 0.)
    } else {
        (c.arg() - phase, (-b).arg() - phase)
    };
    let candidate = gate("u3", &ops[indices[0]].1, &[theta, phi, lambda]);
    let (e, f, g, h) = matrix(&candidate)?;
    let scalar = Complex64::from_polar(1., phase);
    if [(a, e), (b, f), (c, g), (d, h)]
        .iter()
        .any(|&(x, y)| (x - scalar * y).norm() > 1e-14)
    {
        return None;
    }
    Some((candidate, phase))
}

// Shift a commuting single-wire gate across a controlled gate when that
// joins another local run. Move the intervening instructions as a group so
// the relative order on the other operand cannot change.
fn commute_single(op: &Operand, pair: &Operand) -> bool {
    let target = pair.1[1] == op.1[0];
    match pair.0.as_str() {
        "cx" | "crx" if target => matches!(op.0.as_str(), "x" | "rx"),
        "cy" | "cry" if target => matches!(op.0.as_str(), "y" | "ry"),
        "cz" | "cx" | "cy" | "crx" | "cry" | "rzz" => {
            matches!(op.0.as_str(), "z" | "rz" | "s" | "sdg" | "phase")
        }
        "ryy" => matches!(op.0.as_str(), "y" | "ry"),
        "rxx" => matches!(op.0.as_str(), "x" | "rx"),
        _ => false,
    }
}

fn join_runs(ops: &[Operand], order: &mut [usize]) {
    for i in 0..order.len() {
        let op = &ops[order[i]];
        if op.1.len() != 1 {
            continue;
        }
        let q = op.1[0];
        let mut moved = false;
        for j in i + 1..(i + 33).min(order.len()) {
            let next = &ops[order[j]];
            if !next.1.contains(&q) {
                continue;
            }
            if next.1.len() == 1 {
                if moved {
                    order[i..j].rotate_left(1);
                }
                break;
            }
            if !commute_single(op, next) {
                break;
            }
            moved = true;
        }
    }
}

pub(super) type Edit = (usize, Option<Operand>);

/// Use one extra RZ to pay the combined scalar phase of all local runs.
/// No phase may cross measurements, controls or any non-unitary boundary.
#[pyfunction]
pub(super) fn compact_standard_blocks(width: usize, ops: Vec<Operand>) -> Option<Vec<Edit>> {
    for (name, w, p) in &ops {
        if w.iter().any(|&q| q >= width)
            || p.iter()
                .any(|x| !x.is_finite() || x.abs() > 1e4 || (x.abs() > 0. && x.abs() < 1e-11))
        {
            return None;
        }
        match (name.as_str(), w.as_slice(), p.len()) {
            ("cx" | "cz", [a, b], 0) if a != b => (),
            ("h" | "x" | "y" | "z" | "s" | "sdg", [_], 0) => (),
            ("rx" | "ry" | "rz" | "phase", [_], 1) => (),
            ("u3", [_], 3) => (),
            _ => return None,
        }
    }
    let (blocks, _) = Members::collect(width, &ops);
    let mut best = standard_edits(width, &ops, &blocks)?;
    // Contracting a block can expose a second window across its boundary.
    let mut reduced = reduce_windows(&ops, &blocks);
    for _ in 0..4 {
        let Some(shorter) = reduced.take() else {
            break;
        };
        let (runs, _) = Members::collect(width, &shorter);
        let Some(edits) = standard_edits(width, &shorter, &runs) else {
            break;
        };
        reduced = reduce_windows(&shorter, &runs);
        let mut word: Vec<_> = shorter.into_iter().map(Some).collect();
        for (pos, op) in edits {
            word[pos] = op;
        }
        let mut live = word.into_iter().flatten();
        let candidate = (0..ops.len()).map(|i| (i, live.next())).collect::<Vec<_>>();
        let before = score(width, &ops, &best);
        let after = score(width, &ops, &candidate);
        if after < before && after.1 <= before.1 && after.2 <= before.2 {
            best = candidate;
        }
    }
    Some(best)
}

fn standard_edits(width: usize, ops: &[Operand], blocks: &[Members]) -> Option<Vec<Edit>> {
    let mut best = compact(width, ops.to_vec(), blocks, false, &[])?;
    if best
        .iter()
        .any(|(_, op)| op.as_ref().is_some_and(|op| op.0 == "rxx"))
    {
        let other = compact(width, ops.to_vec(), blocks, true, &[])?;
        if score(width, ops, &other) < score(width, ops, &best) {
            best = other;
        }
    }
    // Compare full schedules so that an otherwise useful replacement
    // cannot undo reductions on unrelated blocks.
    if blocks.iter().any(|b| b.indices.len() >= 3) {
        let mut synthesized = vec![None; blocks.len()];
        for (slot, block) in synthesized.iter_mut().zip(blocks) {
            *slot = kak_word(ops, block);
        }
        if synthesized.iter().any(Option::is_some) {
            let candidate = compact(width, ops.to_vec(), blocks, false, &synthesized)?;
            let before = score(width, ops, &best);
            let after = score(width, ops, &candidate);
            if after.0 < before.0 && after.1 <= before.1 && after.2 <= before.2 {
                best = candidate;
            }
        }
    }
    Some(best)
}

fn score(width: usize, ops: &[Operand], edits: &[Edit]) -> (usize, usize, usize) {
    let mut layers = vec![0; width];
    let mut count = 0;
    let mut pairs = 0;
    let mut changes = edits.iter().peekable();
    for (i, original) in ops.iter().enumerate() {
        let op = if changes.peek().is_some_and(|edit| edit.0 == i) {
            let Some(op) = &changes.next().unwrap().1 else {
                continue;
            };
            op
        } else {
            original
        };
        let layer = op.1.iter().map(|&q| layers[q]).max().unwrap() + 1;
        for &q in &op.1 {
            layers[q] = layer;
        }
        count += 1;
        pairs += usize::from(op.1.len() == 2);
    }
    (pairs, layers.into_iter().max().unwrap_or(0), count)
}

// Price the extra scalar-correction pulse on the contracted dependency
// graph. A forward and a reverse pass give the longest path through each
// fold. Keep the original carrier on ties to preserve stable schedules.
fn phase_carrier(
    width: usize,
    ops: &[Operand],
    order: &[usize],
    folds: &[(&Vec<usize>, Operand, f64)],
) -> usize {
    let mut skip = vec![false; ops.len()];
    for (run, _, _) in folds {
        for &i in &run[1..] {
            skip[i] = true;
        }
    }
    let mut lengths = vec![0; ops.len()];
    let mut layers = vec![0usize; width];
    for reverse in [false, true] {
        layers.fill(0);
        for offset in 0..order.len() {
            let i = order[if reverse {
                order.len() - 1 - offset
            } else {
                offset
            }];
            if skip[i] {
                continue;
            }
            let wires = &ops[i].1;
            let depth = wires.iter().map(|&q| layers[q]).max().unwrap() + 1;
            for &q in wires {
                layers[q] = depth;
            }
            lengths[i] += depth;
        }
    }
    folds
        .iter()
        .enumerate()
        .min_by_key(|(_, (run, _, _))| lengths[run[0]])
        .unwrap()
        .0
}

fn compact(
    width: usize,
    mut ops: Vec<Operand>,
    blocks: &[Members],
    alternate: bool,
    synthesized: &[Option<Vec<Operand>>],
) -> Option<Vec<Edit>> {
    let mut changed = vec![false; ops.len()];
    let mut removed = vec![false; ops.len()];
    for (i, block) in blocks.iter().enumerate() {
        if let Some(Some(word)) = synthesized.get(i) {
            for (j, &pos) in block.indices.iter().enumerate() {
                changed[pos] = true;
                if let Some(op) = word.get(j) {
                    ops[pos] = op.clone();
                } else {
                    removed[pos] = true;
                }
            }
            continue;
        }
        let mut previous = None;
        for (offset, &index) in block.indices.iter().enumerate() {
            if ops[index].1.len() != 2 {
                continue;
            }
            if let Some(begin) = previous {
                let indices = &block.indices[begin..=offset];
                if let Some(replacement) = rewrite(&ops, indices, alternate) {
                    for &pos in indices {
                        changed[pos] = true;
                        removed[pos] = true;
                    }
                    for (&pos, new) in indices.iter().zip(replacement) {
                        ops[pos] = new;
                        removed[pos] = false;
                    }
                    previous = None;
                    continue;
                }
            }
            previous = Some(offset);
        }
    }
    let mut order: Vec<_> = (0..ops.len()).filter(|&p| !removed[p]).collect();
    join_runs(&ops, &mut order);
    order.reverse();
    join_runs(&ops, &mut order);
    order.reverse();
    let mut runs = Vec::new();
    let mut open = vec![Vec::new(); width];
    for &pos in &order {
        let w = &ops[pos].1;
        if w.len() == 1 {
            open[w[0]].push(pos);
        } else {
            for &q in w {
                if open[q].len() > 1 {
                    runs.push(std::mem::take(&mut open[q]));
                }
                open[q].clear();
            }
        }
    }
    runs.extend(open.into_iter().filter(|r| r.len() > 1));
    let folds: Vec<_> = runs
        .iter()
        .filter_map(|run| fold_run(&ops, run).map(|(op, phase)| (run, op, phase)))
        .collect();
    let phase = super::principal(folds.iter().map(|r| r.2).sum());
    // For an anti-diagonal unitary both nonzero entries carry an
    // independent azimuth. Absorb the scalar there without an extra pulse.
    let anti = folds
        .iter()
        .position(|(_, op, _)| op.2[0] == std::f64::consts::PI);
    let extra = phase != 0. && anti.is_none();
    if folds.iter().map(|r| r.0.len() - 1).sum::<usize>() > usize::from(extra) {
        let carrier = if extra && folds.len() > 1 && folds.iter().all(|(_, op, _)| op.2[0] != 0.) {
            phase_carrier(width, &ops, &order, &folds)
        } else {
            0
        };
        for (k, (run, mut op, _)) in folds.into_iter().enumerate() {
            for &pos in run {
                changed[pos] = true;
                removed[pos] = true;
            }
            if Some(k) == anti {
                op.2[1] += phase;
                op.2[2] += phase;
            } else if k == carrier && extra {
                op.2[1] += 2. * phase;
                ops[run[1]] = gate("rz", &op.1, &[-2. * phase]);
                removed[run[1]] = false;
            }
            if op.2[0] != 0. || (op.2[1] + op.2[2]) % std::f64::consts::TAU != 0. {
                ops[run[0]] = op;
                removed[run[0]] = false;
            }
        }
    }
    // Place the surviving operations in the selected order, retaining all
    // unchanged instruction objects at their original positions when possible.
    let mut survivors = order.into_iter().filter(|&j| !removed[j]);
    let mut edits = Vec::new();
    for pos in 0..ops.len() {
        if removed[pos] {
            edits.push((pos, None));
        } else {
            let j = survivors.next()?;
            if changed[j] || j != pos {
                edits.push((pos, Some(ops[j].clone())));
            }
        }
    }
    Some(edits)
}

// Use the same verified Weyl decomposition as the CZ backend, but reduce
// each Euler run to one named gate and preserve the absolute scalar phase.
fn kak_word(ops: &[Operand], block: &Members) -> Option<Vec<Operand>> {
    use super::two_qubit_blocks::block_matrix;
    let indices = &block.indices;
    let pairs = indices.iter().filter(|&&i| ops[i].1.len() == 2).count();
    if pairs < 2
        || indices.len() < 3
        || indices.iter().any(|&i| {
            let (name, w, p) = &ops[i];
            w.len() == 1 && one_qubit_matrix(name, p).is_none()
        })
    {
        return None;
    }
    // A trailing single-qubit member can outlive ownership of the other
    // wire. Replacing the block in place must not cross another interaction.
    let mut members = indices.iter().copied().peekable();
    for i in indices[0]..=*indices.last()? {
        if members.peek() == Some(&i) {
            members.next();
        } else if ops[i].1.iter().any(|q| block.wires.contains(q)) {
            return None;
        }
    }
    let target = block_matrix(ops, block);
    // An even number of real reflections is a special orthogonal
    // operator. Its two commuting quaternion factors need just two CXs.
    let real = pairs > 2
        && pairs % 2 == 0
        && indices
            .iter()
            .all(|&i| matches!(ops[i].0.as_str(), "cx" | "cz" | "ry"));
    let word = if real {
        real_pair(&target, block.wires)
    } else {
        complex_pair(target, block.wires, pairs)?
    };
    if word.len() > indices.len() {
        return None;
    }
    let synthesized = block_matrix(
        &word,
        &Members {
            wires: block.wires,
            indices: (0..word.len()).collect(),
        },
    );
    target
        .iter()
        .flatten()
        .zip(synthesized.iter().flatten())
        .all(|(a, b)| (a - b).norm() < 1e-13)
        .then_some(word)
}

fn complex_pair(
    target: super::unitary_synthesis::Matrix4,
    wires: [usize; 2],
    pairs: usize,
) -> Option<Vec<Operand>> {
    use super::static_pipeline::{CZ, RX};
    let (pulses, mut phase) = super::unitary_synthesis::synthesize(target)?;
    if pulses.iter().filter(|g| g.0 == CZ).count() >= pairs {
        return None;
    }
    let mut word = Vec::new();
    let mut cursor = 0;
    while cursor < pulses.len() {
        let (tag, q, _, _) = pulses[cursor];
        if tag == CZ {
            word.push(gate("cz", &wires, &[]));
            cursor += 1;
            continue;
        }
        let mut local = Vec::new();
        while let Some(&(kind, wire, _, angle)) = pulses.get(cursor) {
            if kind == CZ || wire != q {
                break;
            }
            local.push(gate(
                if kind == RX { "rx" } else { "rz" },
                &[wires[q]],
                &[angle],
            ));
            cursor += 1;
        }
        if local.len() == 1 {
            word.push(local.pop()?);
        } else {
            let (op, scalar) = fold_run(&local, &(0..local.len()).collect::<Vec<_>>())?;
            phase += scalar;
            word.push(op);
        }
    }
    phase = super::principal(phase);
    if phase.abs() > 1e-14 {
        let pos = word.iter().position(|op| op.0 == "u3")?;
        word[pos].2[1] += 2. * phase;
        let wire = word[pos].1[0];
        word.insert(pos + 1, gate("rz", &[wire], &[-2. * phase]));
    }

    Some(word)
}

// With J=-iY the triples (JI,ZJ,J·Z ⊗ J) and (IJ,JX,J ⊗ J·X)
// generate commuting quaternion algebras. The sixteen products form
// an orthogonal signed-permutation basis. In SO(4) the coefficient
// matrix is an outer product, so a single well-scaled row recovers
// both factors without an eigensolver.
fn real_pair(target: &super::unitary_synthesis::Matrix4, wires: [usize; 2]) -> Vec<Operand> {
    use std::array::from_fn;
    // Each generator maps a column to (row,sign).
    let act = |left: bool, axis: usize, mut col: usize| {
        let mut sign = 1.;
        if axis >= 2 {
            if left {
                if col == 1 || col == 2 {
                    sign = -sign;
                }
                col ^= 1;
            } else {
                if col >= 2 {
                    sign = -sign;
                }
                col ^= 3;
            }
        }
        if axis % 2 == 1 {
            let mask = if left { 2 } else { 1 };
            if col & mask != 0 {
                sign = -sign;
            }
            col ^= mask;
        }
        (col, sign)
    };
    let coefficients: [[f64; 4]; 4] = from_fn(|i| {
        from_fn(|j| {
            (0..4)
                .map(|col| {
                    let (k, r) = act(false, j, col);
                    let (row, l) = act(true, i, k);
                    l * r * target[row][col].re
                })
                .sum::<f64>()
                / 4.
        })
    });
    let dot = |a: &[f64; 4], b: &[f64; 4]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut right = *coefficients
        .iter()
        .max_by(|a, b| dot(a, a).total_cmp(&dot(b, b)))
        .unwrap();
    let norm = dot(&right, &right).sqrt();
    right.iter_mut().for_each(|x| *x /= norm);
    let left = coefficients.map(|row| dot(&row, &right));
    // Decompose exp(A*a) exp(B*b) exp(A*c) in execution order.
    // CX conjugation maps the two local generators to JX and ZJ.
    let angles = |[w, x, y, z]: [f64; 4]| {
        let sum = x.atan2(w);
        let diff = z.atan2(y);
        [sum - diff, 2. * y.hypot(z).atan2(w.hypot(x)), sum + diff]
    };
    let [a, b] = wires;
    let [x, y, z] = angles(left);
    let [u, v, w] = angles(right);
    let mut out = Vec::with_capacity(8);
    for (i, (first, second)) in [(x, u), (v, y), (z, w)].into_iter().enumerate() {
        if i > 0 {
            out.push(gate("cx", &wires, &[]));
        }
        for (wire, angle) in [(a, first), (b, second)] {
            if angle.abs() > 1e-14 {
                out.push(gate("ry", &[wire], &[angle]));
            }
        }
    }
    out
}

// Work only between consecutive interactions owned by the same two wires.
// Unlike replacing an entire collected block, this can never move a trailing
// local operation past the next interaction on the other wire.
pub(super) fn reduce_windows(ops: &[Operand], blocks: &[Members]) -> Option<Vec<Operand>> {
    let mut edits = Vec::new();
    for block in blocks {
        let pair_positions: Vec<_> = block
            .indices
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| (ops[j].1.len() == 2).then_some(i))
            .collect();
        let mut start = 0;
        while start + 1 < pair_positions.len() {
            let mut used = false;
            for span in [2, 1] {
                let Some(&end) = pair_positions.get(start + span) else {
                    continue;
                };
                let idx = &block.indices[pair_positions[start]..=end];
                if idx.len() > 14 {
                    continue;
                }
                let middle = if span == 2 {
                    Some(pair_positions[start + 1] - pair_positions[start])
                } else {
                    None
                };
                if let Some(word) = contract(ops, idx, block.wires, middle) {
                    let mut items = word.into_iter();
                    edits.extend(idx.iter().map(|&i| (i, items.next())));
                    start += span + 1;
                    used = true;
                    break;
                }
            }
            if !used {
                start += 1;
            }
        }
    }
    if edits.is_empty() {
        return None;
    }
    let mut output: Vec<_> = ops.iter().cloned().map(Some).collect();
    for (i, item) in edits {
        output[i] = item;
    }
    Some(output.into_iter().flatten().collect())
}

fn contract(
    ops: &[Operand],
    idx: &[usize],
    wires: [usize; 2],
    middle: Option<usize>,
) -> Option<Vec<Operand>> {
    use super::two_qubit_blocks::block_matrix;
    let first = &ops[idx[0]];
    let last = &ops[*idx.last()?];
    if first != last || !matches!(first.0.as_str(), "cx" | "cz") {
        return None;
    }
    let local = |i: usize| ops[idx[i]].clone();
    let mut word = Vec::new();
    if let Some(mid) = middle {
        // C A C B C = B C A when C A C commutes with B and C² = I.
        // Test the actual product so an incompatible rotation cannot pass.
        let pivot = &ops[idx[mid]];
        if pivot == first {
            word.extend((mid + 1..idx.len() - 1).map(local));
            word.push(first.clone());
            word.extend((1..mid).map(local));
        } else if first.0 != pivot.0 {
            // CX CZ CX = Z(control) CZ and CZ CX CZ = Z(control) CX.
            // Pull commuting local gates out before the conjugation.
            if (1..idx.len() - 1).any(|i| i != mid && !commute_single(&ops[idx[i]], first)) {
                return None;
            }
            let control = if first.0 == "cx" {
                first.1[0]
            } else {
                pivot.1[0]
            };
            word.extend((1..mid).map(local));
            word.push(gate("z", &[control], &[]));
            word.push(pivot.clone());
            word.extend((mid + 1..idx.len() - 1).map(local));
        } else {
            return None;
        }
    } else {
        // Conjugation distributes over products of local Paulis.
        for &j in &idx[1..idx.len() - 1] {
            let op = &ops[j];
            if commute_single(op, first) {
                word.push(op.clone());
            } else if matches!(op.0.as_str(), "x" | "y" | "z") {
                word.extend(rewrite(ops, &[idx[0], j, *idx.last()?], false)?);
            } else {
                return None;
            }
        }
    }
    if word.len() > idx.len() {
        return None;
    }
    let target = block_matrix(
        ops,
        &Members {
            wires,
            indices: idx.to_vec(),
        },
    );
    let actual = block_matrix(
        &word,
        &Members {
            wires,
            indices: (0..word.len()).collect(),
        },
    );
    target
        .iter()
        .flatten()
        .zip(actual.iter().flatten())
        .all(|(x, y)| (x - y).norm() < 1e-13)
        .then_some(word)
}
