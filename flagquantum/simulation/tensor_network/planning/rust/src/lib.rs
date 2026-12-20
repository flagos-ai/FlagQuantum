//! Optional, metadata-only CPU kernels for FlagQuantum tensor-network planning.
mod greedy;
mod slicing;

use pyo3::prelude::*;
use std::collections::VecDeque;

type Term = Vec<(usize, usize)>;

#[pyfunction]
fn greedy_path(
    py: Python<'_>,
    terms: Vec<Option<Term>>,
    dims: Vec<u128>,
    counts: Vec<usize>,
    edges: Vec<usize>,
    limit: usize,
) -> Option<Vec<(usize, usize)>> {
    py.detach(move || greedy::search(terms, dims, counts, edges, limit))
}

// Traverse incidence lists directly. Expand each hyperedge once per source,
// avoiding the quadratic clique expansion of a high-degree hyperedge.
#[pyfunction]
fn distances(
    py: Python<'_>,
    edges: Vec<Vec<usize>>,
    ids: Vec<i64>,
    targets: Vec<usize>,
) -> Option<Vec<(i64, i64, usize)>> {
    py.detach(move || {
        let mut incident = vec![Vec::new(); ids.len()];
        for (ix, edge) in edges.iter().enumerate() {
            for &i in edge {
                incident.get_mut(i)?.push(ix);
            }
        }
        let mut result = Vec::new();
        for &source in &targets {
            let mut distance = vec![usize::MAX; ids.len()];
            *distance.get_mut(source)? = 0;
            let mut seen = vec![false; edges.len()];
            let mut queue = VecDeque::from([source]);
            while let Some(node) = queue.pop_front() {
                for &ix in &incident[node] {
                    if seen[ix] {
                        continue;
                    }
                    seen[ix] = true;
                    for &next in &edges[ix] {
                        if distance[next] == usize::MAX {
                            distance[next] = distance[node] + 1;
                            queue.push_back(next);
                        }
                    }
                }
            }
            for &other in &targets {
                if ids[source] < *ids.get(other)? && distance[other] != usize::MAX {
                    result.push((ids[source], ids[other], distance[other]));
                }
            }
        }
        Some(result)
    })
}

// Invert dense labels without packing user labels or node IDs into machine
// integers. Each repeated index contributes one incidence, in input order.
#[pyfunction]
fn incidence(py: Python<'_>, terms: Vec<Vec<usize>>) -> PyResult<Vec<Vec<usize>>> {
    py.detach(move || {
        let mut edges: Vec<Vec<usize>> = Vec::new();
        for (node, term) in terms.into_iter().enumerate() {
            for label in term {
                if label == edges.len() {
                    edges.push(Vec::new());
                }
                edges
                    .get_mut(label)
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "labels must be dense in first-seen order",
                        )
                    })?
                    .push(node);
            }
        }
        Ok(edges)
    })
}

#[pymodule]
fn _tn_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(greedy_path, module)?)?;
    module.add_function(wrap_pyfunction!(incidence, module)?)?;
    module.add_function(wrap_pyfunction!(distances, module)?)?;
    module.add_function(wrap_pyfunction!(slicing::slice_indices, module)?)?;
    Ok(())
}
