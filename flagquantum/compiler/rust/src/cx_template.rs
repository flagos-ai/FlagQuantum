//! CX pulse templates adapted from FlagQuantum two_qubit_synthesis.py and
//! Qiskit 2.6.2 basis_decomposer.rs, (C) Copyright IBM 2026, Apache-2.0.
//! Emit relative wire indices so the IR retains arbitrary qubit labels.
//! The caller checks the complete operator before accepting the proposal.
use super::device_pulses::{
    euler_leaves, Local,
    Pulse::{self, Cx, Rz, Sx},
};
use super::principal;
use super::static_pipeline::Operand;
use super::two_qubit_blocks::pulse_mul;
use num_complex::Complex64 as C;
use pyo3::prelude::*;
use std::f64::consts::{FRAC_PI_2 as HALF, PI};

#[inline(never)]
fn rx(t: f64) -> Local {
    let c = C::from((0.5 * t).cos());
    // Keep the scalar sin/cos calls separate. The paired libm routine
    // on macOS can shift an emitted Euler angle by one ulp.
    let s = C::new(0., -std::hint::black_box(0.5 * t).sin());
    [[c, s], [s, c]]
}
#[inline(never)]
fn rz(t: f64) -> Local {
    let (s, c) = (0.5 * t).sin_cos();
    let z = C::new(c, s);
    [[z.conj(), C::ZERO], [C::ZERO, z]]
}

// Keep the same scalar products and phase branches as the IR. In particular,
// the determinant fixes the phase sum near an anti-diagonal factor.
fn zyz([[a, b], [c, d]]: Local, fused: bool) -> [f64; 3] {
    if c.norm() <= 1e-12 {
        return [0., 0., principal(d.arg() - a.arg())];
    }
    if a.norm() <= 1e-12 {
        return [PI, principal(c.arg()), principal(b.arg() - PI)];
    }
    let det = pulse_mul(a, d, fused) - pulse_mul(b, c, fused);
    [
        2. * c.norm().atan2(a.norm()),
        principal(c.arg() - a.arg()),
        principal(det.arg() - c.arg() - a.arg()),
    ]
}

pub(super) fn local(word: &mut Vec<Pulse>, q: usize, m: Local, fused: bool) {
    let [mut t, p, l] = zyz(m, fused);
    if (t - HALF).abs() <= 4. * f64::EPSILON {
        t = HALF;
    }
    euler_leaves(word, q, t, p, l);
}

fn multiply(a: Local, b: Local, fused: bool) -> Local {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            C::ZERO + pulse_mul(a[i][0], b[0][j], fused) + pulse_mul(a[i][1], b[1][j], fused)
        })
    })
}

pub(super) fn valid([[a, b], [c, d]]: Local, fused: bool) -> bool {
    let dot =
        |x: C, y: C, u: C, v: C| pulse_mul(x.conj(), u, fused) + pulse_mul(y.conj(), v, fused);
    (dot(a, c, a, c) - C::ONE).norm() <= 1e-9
        && (dot(b, d, b, d) - C::ONE).norm() <= 1e-9
        && dot(a, c, b, d).norm() <= 1e-9
}

/// Return an empty word for a cost rejection and None for scalar fallback.
#[pyfunction]
pub(super) fn cx_pulse_template(
    factors: Vec<Local>,
    baseline: Option<Vec<Local>>,
    fused: bool,
) -> Option<Vec<Operand>> {
    Some(
        template(&factors, baseline.as_deref(), fused)?
            .into_iter()
            .map(Pulse::operand)
            .collect(),
    )
}

pub(super) fn template(
    factors: &[Local],
    baseline: Option<&[Local]>,
    fused: bool,
) -> Option<Vec<Pulse>> {
    let n = factors.len();
    let ordinary = match (n, baseline) {
        (6, None) => &factors[..],
        (8, Some(base)) if base.len() == 8 => base,
        _ => return None,
    };
    if !ordinary.iter().chain(factors).all(|&m| valid(m, fused)) {
        return None;
    }
    let h = C::from(2.0_f64.sqrt().recip());
    let had = [[h, h], [h, -h]];
    let mul = |a, b| multiply(a, b, fused);
    let zxz = |m| {
        let [t, p, l] = zyz(m, fused);
        [l - HALF, t, p + HALF]
    };
    let mut c = [[0.; 3]; 4];
    let mut t = [[0.; 3]; 4];
    for (i, pair) in factors.chunks_exact(2).enumerate() {
        c[i] = zxz(pair[0]);
        t[i] = zxz(mul(mul(had, pair[1]), had));
    }
    let mut word = Vec::with_capacity(32);
    let emit = |word: &mut Vec<Pulse>, q, m| local(word, q, m, fused);
    let start_c = mul(rx(c[0][1]), rz(c[0][0]));
    let start_t = mul(rx(t[0][2] + t[1][0]), mul(rz(t[0][1]), rx(t[0][0])));
    if n == 6 {
        emit(&mut word, 0, mul(rz(c[0][2] + c[1][0] + HALF), start_c));
        emit(&mut word, 1, start_t);
        word.extend([
            Cx(0, 1),
            Sx(0),
            Rz(0, c[1][1] - PI),
            Sx(0),
            Rz(1, t[1][1]),
            Cx(0, 1),
        ]);
        emit(
            &mut word,
            0,
            mul(rz(c[2][2]), mul(rx(c[2][1]), rz(c[1][2] + c[2][0] + HALF))),
        );
        emit(
            &mut word,
            1,
            mul(rx(t[2][2]), mul(rz(t[2][1]), rx(t[1][2] + t[2][0]))),
        );
    } else {
        let x12 = c[1][2] + c[2][0];
        let multiple = x12.sin().abs() <= 1e-13;
        let leading = if multiple {
            c[0][2] - (x12 - c[1][0])
        } else {
            c[0][2] + c[1][0]
        };
        emit(&mut word, 0, mul(had, mul(rz(leading), start_c)));
        emit(&mut word, 1, mul(had, start_t));
        word.push(Cx(1, 0));
        word.push(Rz(
            0,
            if multiple && x12.cos() < 0. {
                -c[1][1]
            } else {
                c[1][1]
            },
        ));
        if !multiple {
            emit(&mut word, 0, rx(x12));
        }
        emit(&mut word, 1, rx(t[1][1]));
        word.extend([Rz(1, t[1][2] + t[2][0]), Cx(1, 0), Rz(0, c[2][1])]);
        emit(&mut word, 1, rx(t[2][1]));
        word.push(Cx(1, 0));
        emit(
            &mut word,
            0,
            mul(
                rz(c[3][2]),
                mul(rx(c[3][1]), mul(rz(c[2][2] + c[3][0]), had)),
            ),
        );
        emit(
            &mut word,
            1,
            mul(
                rx(t[3][2]),
                mul(rz(t[3][1]), mul(rx(t[2][2] + t[3][0]), had)),
            ),
        );
    }
    let mut base = Vec::with_capacity(40);
    for &m in ordinary {
        emit(&mut base, 0, m);
    }
    let sx = |w: &[Pulse]| w.iter().filter(|p| matches!(p, Sx(_))).count();
    if sx(&word) > sx(&base) || word.len() >= base.len() + n / 2 - 1 {
        return Some(Vec::new());
    }
    Some(word)
}
