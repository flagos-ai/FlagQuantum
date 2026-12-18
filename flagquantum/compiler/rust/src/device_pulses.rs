//! Batch lowering for the restored RZ/SX/X/CX pulse candidate.
//! Use the IR's Euler leaves and phase witnesses. The direct device router
//! uses a different decomposition and remains a separate candidate.
use super::static_pipeline::Operand;
use super::two_qubit_blocks::{local_witness, pulse_block, pulse_mul};
use num_complex::Complex64 as C;
use pyo3::prelude::*;
use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2 as HALF, PI};

pub(super) type Local = [[C; 2]; 2];
type Block = ([usize; 2], Vec<usize>, usize, [[C; 4]; 4]);
type Lowered = (Vec<Operand>, Vec<f64>, Vec<Block>);

#[derive(Clone, Copy)]
pub(super) enum Pulse {
    Rz(usize, f64),
    Sx(usize),
    X(usize),
    Cx(usize, usize),
}

impl Pulse {
    pub(super) fn operand(self) -> Operand {
        match self {
            Self::Rz(q, t) => ("rz".into(), vec![q], vec![t]),
            Self::Sx(q) => ("sx".into(), vec![q], vec![]),
            Self::X(q) => ("x".into(), vec![q], vec![]),
            Self::Cx(a, b) => ("cx".into(), vec![a, b], vec![]),
        }
    }
    fn first(self) -> usize {
        match self {
            Self::Rz(q, _) | Self::Sx(q) | Self::X(q) | Self::Cx(q, _) => q,
        }
    }
}

struct Basis {
    sx: Local,
    x: Local,
    fused: bool,
}

fn exp_i(t: f64) -> C {
    C::new(t.cos(), t.sin())
}

pub(super) fn euler_leaves(out: &mut Vec<Pulse>, q: usize, t: f64, p: f64, l: f64) {
    let rz = |out: &mut Vec<Pulse>, angle: f64| {
        if angle.abs() > 1e-12 {
            out.push(Pulse::Rz(q, angle));
        }
    };
    if t == 0. {
        rz(out, p + l);
    } else if t.abs() == HALF {
        rz(out, l - t);
        out.push(Pulse::Sx(q));
        rz(out, p + t);
    } else if t.abs() == PI {
        out.extend([Pulse::Sx(q); 2]);
        rz(out, p + PI - l);
    } else {
        rz(out, l);
        out.push(Pulse::Sx(q));
        rz(out, t - PI);
        out.push(Pulse::Sx(q));
        rz(out, p - PI);
    }
}

impl Basis {
    fn factor(&self, pulse: Pulse) -> (Vec<usize>, Option<Local>) {
        let matrix = match pulse {
            Pulse::Cx(a, b) => return (vec![a, b], None),
            Pulse::X(_) => self.x,
            Pulse::Sx(_) => self.sx,
            Pulse::Rz(_, t) => {
                let scale = exp_i(-0.5 * t);
                [
                    [scale, C::ZERO],
                    [C::ZERO, pulse_mul(scale, exp_i(t), self.fused)],
                ]
            }
        };
        (vec![pulse.first()], Some(matrix))
    }

    fn euler(&self, out: &mut Vec<Pulse>, q: usize, t: f64, p: f64, l: f64) -> Option<f64> {
        let start = out.len();
        euler_leaves(out, q, t, p, l);
        let c = (0.5 * t).cos();
        let s = (0.5 * t).sin();
        let source = [
            [C::from(c), -exp_i(l) * s],
            [exp_i(p) * s, exp_i(p + l) * c],
        ];
        let factors = out[start..].iter().map(|&g| self.factor(g)).collect();
        Some(local_witness(source, factors, self.fused)?.0.arg())
    }

    fn lower(&self, ops: Vec<Operand>) -> Option<(Vec<Pulse>, Vec<f64>)> {
        let mut out = Vec::new();
        let mut phases = Vec::new();
        for (name, wires, params) in ops {
            if !params.iter().all(|v| v.is_finite()) {
                return None;
            }
            match (name.as_str(), wires.as_slice(), params.as_slice()) {
                ("rz", &[q], &[t]) => out.push(Pulse::Rz(q, t)),
                ("sx", &[q], []) => out.push(Pulse::Sx(q)),
                ("x", &[q], []) => out.push(Pulse::X(q)),
                ("cx", &[a, b], []) if a != b => out.push(Pulse::Cx(a, b)),
                ("cz", &[a, b], []) if a != b => {
                    // Match the scalar H-CX-H translation, including the two
                    // identical Hadamard phase witnesses in the same group.
                    let angle = self.euler(&mut out, b, HALF, 0., PI)?;
                    out.push(Pulse::Cx(a, b));
                    euler_leaves(&mut out, b, HALF, 0., PI);
                    phases.push(2. * angle);
                }
                ("i", &[_], []) => (),
                ("y", &[q], []) => phases.push(self.euler(&mut out, q, PI, HALF, HALF)?),
                ("z", &[q], []) => phases.push(self.euler(&mut out, q, 0., 0., PI)?),
                ("t" | "tdg", &[q], []) => {
                    let l = if name == "t" { HALF / 2. } else { -HALF / 2. };
                    phases.push(self.euler(&mut out, q, 0., 0., l)?);
                }
                ("phase" | "u1", &[q], &[t]) => phases.push(self.euler(&mut out, q, 0., 0., t)?),
                ("u2", &[q], &[p, l]) => phases.push(self.euler(&mut out, q, HALF, p, l)?),
                ("ry", &[q], &[t]) => phases.push(self.euler(&mut out, q, t, 0., 0.)?),
                ("rx", &[q], &[t]) => phases.push(self.euler(&mut out, q, t, -HALF, HALF)?),
                ("u3", &[q], &[t, p, l]) => phases.push(self.euler(&mut out, q, t, p, l)?),
                ("h", &[q], []) => phases.push(self.euler(&mut out, q, HALF, 0., PI)?),
                ("s" | "sdg", &[q], []) => {
                    let l = if name == "s" { HALF } else { -HALF };
                    phases.push(self.euler(&mut out, q, 0., 0., l)?);
                }
                ("rxx" | "ryy" | "rzz", &[a, b], &[t]) if a != b => {
                    // S and Sdg contribute opposite phases. The four identical
                    // H phases add exactly, even before the outer compensated sum.
                    if name == "ryy" {
                        out.extend([Pulse::Rz(a, HALF), Pulse::Rz(b, HALF)]);
                    }
                    let h = |q| [Pulse::Rz(q, HALF), Pulse::Sx(q), Pulse::Rz(q, HALF)];
                    if name != "rzz" {
                        let phase = self.euler(&mut out, a, HALF, 0., PI)?;
                        out.extend(h(b));
                        phases.push(4. * phase);
                    }
                    out.extend([Pulse::Cx(a, b), Pulse::Rz(b, t), Pulse::Cx(a, b)]);
                    if name != "rzz" {
                        out.extend(h(a));
                        out.extend(h(b));
                    }
                    if name == "ryy" {
                        out.extend([Pulse::Rz(a, -HALF), Pulse::Rz(b, -HALF)]);
                    }
                }
                _ => return None,
            }
        }
        Some((out, phases))
    }
}

// Match _cz_blocks._collect_blocks for a fully readable pulse word. Close
// a pair on a conflicting CX or at capacity. Claim contiguous leading locals
// only on closure so they cannot force an earlier split.
pub(super) fn collect(word: &[Pulse], limit: usize) -> Vec<([usize; 2], Vec<usize>)> {
    // Most restored words have very few wires. Keep the sparse fallback
    // for arbitrary external wire labels without allocating by maximum id.
    #[derive(Default)]
    struct Owners {
        local: [Option<usize>; 16],
        sparse: HashMap<usize, usize>,
    }
    impl Owners {
        fn get(&self, q: usize) -> Option<usize> {
            match self.local.get(q) {
                Some(slot) => *slot,
                None => self.sparse.get(&q).copied(),
            }
        }
        fn set(&mut self, q: usize, id: Option<usize>) {
            if let Some(slot) = self.local.get_mut(q) {
                *slot = id;
            } else if let Some(value) = id {
                self.sparse.insert(q, value);
            } else {
                self.sparse.remove(&q);
            }
        }
    }
    let mut owners = Owners::default();
    let mut blocks = Vec::<([usize; 2], Vec<usize>)>::new();
    let mut claimed = vec![false; word.len()];
    for (i, &pulse) in word.iter().enumerate() {
        let id = if let Pulse::Cx(a, b) = pulse {
            let pair = [a.min(b), a.max(b)];
            if let Some(id) = owners.get(a).filter(|&k| blocks[k].0 == pair) {
                id
            } else {
                for q in pair {
                    if let Some(old) = owners.get(q) {
                        for w in blocks[old].0 {
                            owners.set(w, None);
                        }
                    }
                }
                let id = blocks.len();
                blocks.push((pair, Vec::new()));
                for q in pair {
                    owners.set(q, Some(id));
                }
                id
            }
        } else if let Some(id) = owners.get(pulse.first()) {
            id
        } else {
            continue;
        };
        claimed[i] = true;
        let (pair, indices) = &mut blocks[id];
        indices.push(i);
        if indices.len() == limit {
            for q in *pair {
                owners.set(q, None);
            }
        }
    }
    // Leading ranges end immediately before a CX, so ranges of distinct
    // blocks cannot overlap and may be filled in creation order.
    for (pair, indices) in &mut blocks {
        let first = indices[0];
        let mut start = first;
        while start > 0
            && first - start + indices.len() < limit
            && !claimed[start - 1]
            && pair.contains(&word[start - 1].first())
        {
            start -= 1;
        }
        indices.splice(0..0, start..first);
    }
    blocks
}

#[pyfunction]
pub(super) fn lower_device_pulses(
    ops: Vec<Operand>,
    sx: Local,
    x: Local,
    fused: bool,
    limit: usize,
) -> Option<Lowered> {
    if limit == 0 {
        return None;
    }
    let basis = Basis { sx, x, fused };
    let (word, phases) = basis.lower(ops)?;
    let mut blocks = Vec::new();
    for (pair, indices) in collect(&word, limit) {
        let count = indices
            .iter()
            .filter(|&&i| matches!(word[i], Pulse::Cx(..)))
            .count();
        if count < 2 {
            continue;
        }
        let gates = indices.iter().map(|&i| basis.factor(word[i])).collect();
        let (matrix, minimal) = pulse_block(pair, gates, fused)?;
        if !minimal {
            blocks.push((pair, indices, count, matrix));
        }
    }
    Some((
        word.into_iter().map(Pulse::operand).collect(),
        phases,
        blocks,
    ))
}

/// Emit the device word without constructing temporary IR instructions.
/// The caller provides factors in application order, with mirrored factors
/// only for the reversed three-CX template. A failed witness requests the
/// existing scalar/IR path, never an unchecked replacement.
#[pyfunction]
pub(super) fn verified_cx_word(
    matrix: [[C; 4]; 4],
    factors: Vec<Local>,
    mirrored: Option<Vec<Local>>,
    sx: Local,
    x: Local,
    fused: bool,
) -> Option<(Vec<Operand>, C)> {
    use super::cx_template::{local, template, valid};
    use super::two_qubit_blocks::pulse_witness;
    if !matches!(factors.len(), 2 | 4 | 6 | 8) || !factors.iter().all(|&m| valid(m, fused)) {
        return None;
    }
    let basis = Basis { sx, x, fused };
    let verify = |word: &[Pulse]| {
        let gates = word.iter().map(|&p| basis.factor(p)).collect();
        let (phase, error) = pulse_witness(matrix, [0, 1], gates, fused)?;
        (error <= 1e-13 && (phase.norm() - 1.).abs() <= 1e-12).then_some(phase)
    };
    let mut word = match (factors.len(), mirrored.as_deref()) {
        (2 | 4, None) => Vec::new(),
        (6, None) => template(&factors, None, fused)?,
        (8, Some(m)) => {
            let mut candidate = template(m, Some(&factors), fused)?;
            for p in &mut candidate {
                match p {
                    Pulse::Rz(q, _) | Pulse::Sx(q) | Pulse::X(q) => *q = 1 - *q,
                    Pulse::Cx(a, b) => {
                        *a = 1 - *a;
                        *b = 1 - *b;
                    }
                }
            }
            candidate
        }
        _ => return None,
    };
    if word.is_empty() {
        for (i, pair) in factors.chunks_exact(2).enumerate() {
            if i != 0 {
                word.push(Pulse::Cx(0, 1));
            }
            local(&mut word, 0, pair[0], fused);
            local(&mut word, 1, pair[1], fused);
        }
    }
    let phase = verify(&word)?;
    Some((word.into_iter().map(Pulse::operand).collect(), phase))
}

#[cfg(test)]
mod tests {
    use super::{collect, Pulse::*};

    #[test]
    fn sparse_and_inline_owners_release_each_other() {
        let word = [Cx(0, 32), X(32), Cx(32, 1), X(0), Cx(0, 32)];
        assert_eq!(
            collect(&word, 24),
            vec![
                ([0, 32], vec![0, 1]),
                ([1, 32], vec![2]),
                ([0, 32], vec![3, 4])
            ]
        );
    }

    #[test]
    fn leading_pulses_use_remaining_capacity_only() {
        let word = [Sx(0), X(1), Cx(1, 0), X(0), Cx(0, 1), Cx(1, 0), Sx(1)];
        assert_eq!(
            collect(&word, 3),
            vec![([0, 1], vec![2, 3, 4]), ([0, 1], vec![5, 6])]
        );
        assert_eq!(collect(&word, 6), vec![([0, 1], vec![1, 2, 3, 4, 5, 6])]);
    }

    #[test]
    fn conflict_closes_both_pairs_without_reclaiming_locals() {
        let word = [
            X(0),
            Cx(0, 1),
            Cx(3, 2),
            Sx(2),
            X(1),
            Cx(1, 2),
            Cx(3, 2),
            Cx(0, 1),
        ];
        assert_eq!(
            collect(&word, 64),
            vec![
                ([0, 1], vec![0, 1, 4]),
                ([2, 3], vec![2, 3]),
                ([1, 2], vec![5]),
                ([2, 3], vec![6]),
                ([0, 1], vec![7])
            ]
        );
    }
}
