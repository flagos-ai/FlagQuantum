//! Adapt the reference target to the shared operand search.
use anyhow::Result;
use qiskit_transpiler::target::Target;

#[path = "../../../../flagquantum/compiler/rust/src/interaction_search.rs"]
mod interaction_search;

type Edge = (u32, u32);

pub fn search(
    target: &Target,
    width: u32,
    pairs: Vec<Edge>,
    incumbent: usize,
    identity_output: bool,
) -> Result<Option<Vec<Edge>>> {
    if !(2..=6).contains(&width) || pairs.len() > 64 || incumbent < 2 {
        return Ok(None);
    }
    let graph = target.coupling_graph()?;
    let neighbors: Vec<Vec<_>> = graph.node_indices()
        .map(|a| graph.neighbors(a).map(|b| b.index()).collect())
        .collect();
    interaction_search::search(&neighbors, pairs, incumbent, identity_output)
        .map_err(anyhow::Error::msg)
}
