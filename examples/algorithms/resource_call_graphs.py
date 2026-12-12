# Copyright 2023 Google LLC
# SPDX-License-Identifier: Apache-2.0
# Adapted from the Qualtran v0.7.0 drawing_call_graph notebook and test declarations.
# https://github.com/quantumlib/Qualtran/blob/bcb17bb25360ed68ce3bc084645db3e929799389/qualtran/drawing/drawing_call_graph.ipynb

"""Draw a symbolic declared resource graph with native Compiler and Drawer owners.

Run python -m examples.algorithms.resource_call_graphs with Graphviz installed.
The atomic declaration costs 100T. The root costs 100*n + 600T. These are
synthetic model counts, and this example emits no quantum circuit.
"""

from flagquantum.compiler.resource_analysis.call_graph import (
    SymbolicCallGraph,
    symbolic_call_graph,
)
from flagquantum.compiler.resource_analysis.declared_fixture import (
    declared_example as declared_example,
)
from flagquantum.compiler.resource_analysis.qec_gate_cost import (
    QECGateCost,
    query_qec_gate_cost,
)
from flagquantum.compiler.resource_analysis.resource_generalization import (
    ResourceCall,
)
from flagquantum.compiler.resource_analysis.resource_model import ComponentCost
from flagquantum.drawer.resources.call_graph import (
    export_call_graph_dot,
    render_call_graph_svg,
)


def annotated_example() -> (
    tuple[SymbolicCallGraph[ResourceCall], dict[ResourceCall, dict[str, str]]]
):
    """Use the existing symbolic graph and recursive QEC cost-query cache."""
    root, declarations = declared_example()
    root_call: ResourceCall = root
    graph = symbolic_call_graph(root_call, declarations)
    costs: dict[ResourceCall, QECGateCost] = {}
    query_qec_gate_cost(root, declared_calls=declarations, cache=costs)
    annotations = {
        node: {
            "T count": str(cost.t),
            "clifford": str(cost.clifford),
            "rot": str(cost.rotation),
        }
        for node, cost in costs.items()
    }
    return graph, annotations


def main() -> None:
    graph, annotations = annotated_example()
    dot = export_call_graph_dot(
        graph.root,
        graph.direct_calls,
        title=lambda node: node.name if isinstance(node, ComponentCost) else str(node),
        annotations=annotations,
    )
    svg = render_call_graph_svg(dot)
    print("Declared root model", annotations[graph.root])
    print("Rendered SVG bytes", len(svg))


if __name__ == "__main__":
    main()
