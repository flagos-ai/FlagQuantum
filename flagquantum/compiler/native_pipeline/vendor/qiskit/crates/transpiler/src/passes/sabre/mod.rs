// This code is part of Qiskit.
//
// (C) Copyright IBM 2022
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

// FlagQuantum exposes the Rust trial-cost hook to its native compiler.

mod dag;
pub mod heuristic;
mod layer;
mod layout;
pub(crate) mod route;
mod vec_map;

use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

pub(crate) use heuristic::Heuristic;
pub(crate) use heuristic::SetScaling;
pub use layout::{
    sabre_layout_and_routing, sabre_layout_and_routing_with_cost, sabre_layout_with_baseline,
};
pub(crate) use route::sabre_routing;
pub use route::{PyRoutingTarget, RoutingResult, TrialCost, sabre_routing_with_cost};

pub fn sabre(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_wrapped(wrap_pyfunction!(route::py_sabre_routing))?;
    m.add_wrapped(wrap_pyfunction!(layout::py_sabre_layout_and_routing))?;
    m.add_class::<route::PyRoutingTarget>()?;
    m.add_class::<heuristic::SetScaling>()?;
    m.add_class::<heuristic::Heuristic>()?;
    m.add_class::<heuristic::BasicHeuristic>()?;
    m.add_class::<heuristic::LookaheadHeuristic>()?;
    m.add_class::<heuristic::DecayHeuristic>()?;
    Ok(())
}
