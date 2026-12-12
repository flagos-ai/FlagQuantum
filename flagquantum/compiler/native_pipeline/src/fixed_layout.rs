//! Access the pinned upstream fixed-layout SabreSwap pass.

use anyhow::{Result, ensure};
use qiskit_circuit::dag_circuit::DAGCircuit;
use qiskit_circuit::nlayout::NLayout;
use qiskit_circuit::{Qubit, VirtualQubit};
use qiskit_transpiler::passes::sabre::{
    PyRoutingTarget, TrialCost, heuristic::Heuristic, sabre_routing_with_cost,
};
use qiskit_transpiler::target::Target;

pub struct FixedRouter {
    routing_target: PyRoutingTarget,
    heuristic: Heuristic,
    components: Vec<usize>,
}

impl FixedRouter {
    pub fn new(target: &Target, heuristic: &Heuristic) -> Result<Self> {
        let graph = target.coupling_graph()?;
        let mut components = vec![usize::MAX; graph.node_count()];
        for start in graph.node_indices() {
            if components[start.index()] != usize::MAX {
                continue;
            }
            let component = start.index();
            components[component] = component;
            let mut frontier = vec![start];
            while let Some(qubit) = frontier.pop() {
                for neighbor in graph.neighbors(qubit) {
                    let slot = &mut components[neighbor.index()];
                    if *slot == usize::MAX {
                        *slot = component;
                        frontier.push(neighbor);
                    }
                }
            }
        }

        Ok(Self {
            routing_target: PyRoutingTarget::from_target(target)?,
            heuristic: heuristic.clone(),
            components,
        })
    }

    pub fn supports_connected_layout_search(&self) -> bool {
        self.components.windows(2).all(|pair| pair[0] == pair[1])
    }

    fn check_components(&self, dag: &DAGCircuit, parent: Option<&[Qubit]>) -> Result<()> {
        let physical = |wire: Qubit| parent.map_or(wire, |parent| parent[wire.index()]);
        for (_, gate) in dag.op_nodes(false) {
            let wires = dag.get_qargs(gate.qubits);
            if let Some(flow) = dag.try_view_control_flow(gate) {
                let child_wires: Vec<_> = wires.iter().copied().map(physical).collect();
                for block in flow.blocks() {
                    self.check_components(block, Some(&child_wires))?;
                }
            } else if wires.len() == 2 {
                ensure!(
                    self.components[physical(wires[0]).index()]
                        == self.components[physical(wires[1]).index()],
                    "fixed layout requires an interaction across disconnected target components",
                );
            }
        }
        Ok(())
    }

    pub fn run(&self, dag: &mut DAGCircuit, seed: u64, trials: usize) -> Result<Vec<Qubit>> {
        self.run_with_cost(dag, seed, trials, None)
    }

    pub fn run_with_cost(
        &self,
        dag: &mut DAGCircuit,
        seed: u64,
        trials: usize,
        cost: Option<&TrialCost<'_>>,
    ) -> Result<Vec<Qubit>> {
        self.check_components(dag, None)?;
        let width = dag.num_qubits() as u32;
        let initial = NLayout::generate_trivial_layout(width);
        let (routed, layout) = sabre_routing_with_cost(
            dag,
            &self.routing_target,
            &self.heuristic,
            &initial,
            trials,
            Some(seed),
            None,
            cost,
        )?;
        *dag = routed;
        Ok((0..width)
            .map(|index| Qubit::from(layout.virtual_to_physical(VirtualQubit::new(index))))
            .collect())
    }
}
